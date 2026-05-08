/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * The OpenSearch Contributors require contributions made to
 * this file be licensed under the Apache-2.0 license or a
 * compatible open source license.
 */

//! `crc32(input)` — MySQL-compatible CRC32 (IEEE 802.3) checksum.
//!
//! Matches MySQL's `CRC32()`:
//! * returns the **unsigned 32-bit** CRC widened to an `i64` (BIGINT) so the
//!   high bit can't wrap to a negative value in consumers;
//! * accepts a single string or binary argument;
//! * propagates NULL row-wise.
//!
//! DataFusion has no built-in `crc32`, so this UDF is the definitive backend
//! for Calcite's `SqlLibraryOperators.CRC32` via the Substrait extension
//! `crc32` declared in `opensearch_scalar_functions.yaml`. Plan-time dispatch:
//! `DataFusionFragmentConvertor#ADDITIONAL_SCALAR_SIGS` maps the Calcite
//! operator → extension name; isthmus serializes the call, datafusion-substrait
//! re-resolves the extension name against `SessionContext`'s UDF registry.
//!
//! The heavy lifting is delegated to `crc32fast` (SIMD-accelerated on x86_64
//! and aarch64). For per-row evaluation we instantiate a fresh hasher each
//! iteration — the hasher is zero-cost to construct and the incremental API
//! would only matter if we batched partial rows across array elements, which
//! we don't.

use std::any::Any;
use std::sync::Arc;

use datafusion::arrow::array::{
    Array, ArrayRef, BinaryArray, Int64Builder, LargeBinaryArray, LargeStringArray, StringArray,
    StringViewArray,
};
use datafusion::arrow::datatypes::DataType;
use datafusion::common::plan_err;
use datafusion::error::{DataFusionError, Result};
use datafusion::execution::context::SessionContext;
use datafusion::logical_expr::{
    ColumnarValue, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, Volatility,
};

pub fn register_all(ctx: &SessionContext) {
    ctx.register_udf(ScalarUDF::from(Crc32Udf::new()));
}

#[derive(Debug, PartialEq, Eq, Hash)]
pub struct Crc32Udf {
    signature: Signature,
}

impl Crc32Udf {
    pub fn new() -> Self {
        // Signature::user_defined lets DF insert the coercion we declare in
        // `coerce_types` below. Volatility::Immutable — CRC32 is a pure
        // function of its input, so the planner can constant-fold literal args.
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
        }
    }
}

impl Default for Crc32Udf {
    fn default() -> Self {
        Self::new()
    }
}

impl ScalarUDFImpl for Crc32Udf {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn name(&self) -> &str {
        "crc32"
    }
    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        if arg_types.len() != 1 {
            return plan_err!("crc32 expects 1 argument, got {}", arg_types.len());
        }
        // MySQL returns BIGINT (unsigned 32-bit widened); we mirror that so
        // consumers see the checksum as a non-negative integer in [0, 2^32).
        Ok(DataType::Int64)
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        if arg_types.len() != 1 {
            return plan_err!("crc32 expects 1 argument, got {}", arg_types.len());
        }
        // Normalise every string/binary variant to Utf8 / Binary so
        // invoke_with_args has only two concrete array types to handle.
        // The canonical output is Utf8 for string-ish inputs and Binary for
        // byte inputs — matching the two YAML impls.
        use DataType::*;
        let coerced = match &arg_types[0] {
            Utf8 | LargeUtf8 | Utf8View => Utf8,
            Binary | LargeBinary | BinaryView => Binary,
            other => {
                return plan_err!(
                    "crc32: arg 0 expected string or binary, got {other:?}"
                )
            }
        };
        Ok(vec![coerced])
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        if args.args.len() != 1 {
            return plan_err!("crc32 expects 1 argument, got {}", args.args.len());
        }
        let n = args.number_rows;
        let arr = args.args[0].clone().into_array(n)?;
        Ok(ColumnarValue::Array(hash_array(&arr, n)?))
    }
}

/// Compute CRC32 for every row in `arr`, returning an [`Int64Array`] of the
/// same length. Null propagation is row-wise: null input → null output.
/// Unsupported array types (shouldn't happen after `coerce_types`) surface as
/// an internal error so the planner layer contract is visibly enforced at
/// runtime.
fn hash_array(arr: &ArrayRef, n: usize) -> Result<ArrayRef> {
    let mut builder = Int64Builder::with_capacity(n);
    match arr.data_type() {
        DataType::Utf8 => append_hashes(
            arr.as_any()
                .downcast_ref::<StringArray>()
                .expect("Utf8 array"),
            &mut builder,
            |a, i| a.value(i).as_bytes(),
        ),
        DataType::LargeUtf8 => append_hashes(
            arr.as_any()
                .downcast_ref::<LargeStringArray>()
                .expect("LargeUtf8 array"),
            &mut builder,
            |a, i| a.value(i).as_bytes(),
        ),
        DataType::Utf8View => append_hashes(
            arr.as_any()
                .downcast_ref::<StringViewArray>()
                .expect("Utf8View array"),
            &mut builder,
            |a, i| a.value(i).as_bytes(),
        ),
        DataType::Binary => append_hashes(
            arr.as_any()
                .downcast_ref::<BinaryArray>()
                .expect("Binary array"),
            &mut builder,
            |a, i| a.value(i),
        ),
        DataType::LargeBinary => append_hashes(
            arr.as_any()
                .downcast_ref::<LargeBinaryArray>()
                .expect("LargeBinary array"),
            &mut builder,
            |a, i| a.value(i),
        ),
        other => {
            return Err(DataFusionError::Internal(format!(
                "crc32: unsupported array type {other:?} after coercion",
            )))
        }
    }
    Ok(Arc::new(builder.finish()) as ArrayRef)
}

/// Walk every row in `arr`, applying `bytes_at(arr, i)` for non-null rows and
/// writing the CRC32 into `builder`. Nulls propagate. Extracted so each
/// concrete array variant in [`hash_array`] is a one-line call.
fn append_hashes<A, F>(arr: &A, builder: &mut Int64Builder, bytes_at: F)
where
    A: Array,
    F: Fn(&A, usize) -> &[u8],
{
    for i in 0..arr.len() {
        if arr.is_null(i) {
            builder.append_null();
        } else {
            builder.append_value(hash_bytes(bytes_at(arr, i)));
        }
    }
}

/// Compute CRC32 of `input` and widen to `i64`. The cast from `u32` to `i64`
/// goes through `u64` first so the high bit of the checksum is preserved as
/// a non-negative value — MySQL behavior.
fn hash_bytes(input: &[u8]) -> i64 {
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(input);
    hasher.finalize() as u64 as i64
}

/// Test helper — convenience wrapper for the common `&str` input shape.
#[cfg(test)]
fn hash_str(s: &str) -> i64 {
    hash_bytes(s.as_bytes())
}

// ─── tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::Int64Array;
    use datafusion::arrow::datatypes::Field;

    // Fixed vector from MySQL's own docs — `SELECT CRC32('MySQL')` = 3259397556.
    // The widened-to-i64 representation must equal that exact value (never
    // negative, never sign-extended).
    #[test]
    fn hash_matches_mysql_reference_vector() {
        assert_eq!(hash_str("MySQL"), 3_259_397_556);
    }

    #[test]
    fn hash_of_empty_string_is_zero() {
        assert_eq!(hash_str(""), 0);
    }

    // High-bit checksum — `hash_str("a")` has the top bit of its u32 set
    // (0xe8b7be43 ≈ 3.9B). Widening must preserve it as positive, not sign-
    // extend into a negative i64. Guards against a naive `as i32 as i64` cast.
    #[test]
    fn high_bit_checksum_stays_non_negative() {
        let out = hash_str("a");
        assert!(out > 0, "u32 high-bit must widen to positive i64, got {out}");
        assert_eq!(out, 0xe8b7_be43);
    }

    #[test]
    fn coerce_types_accepts_every_string_and_binary_variant() {
        let udf = Crc32Udf::new();
        for input in [
            DataType::Utf8,
            DataType::LargeUtf8,
            DataType::Utf8View,
        ] {
            let out = udf.coerce_types(&[input.clone()]).unwrap();
            assert_eq!(out, vec![DataType::Utf8], "coerced {input:?} → Utf8");
        }
        for input in [
            DataType::Binary,
            DataType::LargeBinary,
            DataType::BinaryView,
        ] {
            let out = udf.coerce_types(&[input.clone()]).unwrap();
            assert_eq!(out, vec![DataType::Binary], "coerced {input:?} → Binary");
        }
    }

    #[test]
    fn coerce_types_rejects_numeric() {
        let udf = Crc32Udf::new();
        let err = udf.coerce_types(&[DataType::Int64]).unwrap_err();
        assert!(
            err.to_string().contains("expected string or binary"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn coerce_types_rejects_wrong_arity() {
        let udf = Crc32Udf::new();
        assert!(udf.coerce_types(&[]).is_err());
        assert!(udf
            .coerce_types(&[DataType::Utf8, DataType::Utf8])
            .is_err());
    }

    #[test]
    fn return_type_is_bigint() {
        let udf = Crc32Udf::new();
        assert_eq!(
            udf.return_type(&[DataType::Utf8]).unwrap(),
            DataType::Int64
        );
    }

    // Full UDF: a Utf8 array with a null row must yield a null output row and
    // correctly-hashed non-null rows.
    #[test]
    fn invoke_utf8_array_with_nulls() {
        let udf = Crc32Udf::new();
        let arr = StringArray::from(vec![Some("MySQL"), None, Some("")]);
        let args = ScalarFunctionArgs {
            args: vec![ColumnarValue::Array(Arc::new(arr))],
            number_rows: 3,
            arg_fields: vec![],
            return_field: Arc::new(Field::new("out", DataType::Int64, true)),
            config_options: Arc::new(datafusion::config::ConfigOptions::new()),
        };
        let out = udf.invoke_with_args(args).unwrap();
        let arr = match out {
            ColumnarValue::Array(a) => a,
            _ => panic!("expected array"),
        };
        let arr = arr.as_any().downcast_ref::<Int64Array>().unwrap();
        assert_eq!(arr.value(0), 3_259_397_556);
        assert!(arr.is_null(1));
        assert_eq!(arr.value(2), 0);
    }

    // Binary arrays path — same checksum as Utf8 for equivalent bytes.
    #[test]
    fn invoke_binary_array() {
        let udf = Crc32Udf::new();
        let arr = BinaryArray::from(vec![Some(&b"MySQL"[..]), None]);
        let args = ScalarFunctionArgs {
            args: vec![ColumnarValue::Array(Arc::new(arr))],
            number_rows: 2,
            arg_fields: vec![],
            return_field: Arc::new(Field::new("out", DataType::Int64, true)),
            config_options: Arc::new(datafusion::config::ConfigOptions::new()),
        };
        let out = udf.invoke_with_args(args).unwrap();
        let arr = match out {
            ColumnarValue::Array(a) => a,
            _ => panic!("expected array"),
        };
        let arr = arr.as_any().downcast_ref::<Int64Array>().unwrap();
        assert_eq!(arr.value(0), 3_259_397_556);
        assert!(arr.is_null(1));
    }

    // Scalar input path — DataFusion passes literal args via ScalarFunctionArgs
    // with `number_rows = 1` and a ColumnarValue::Scalar in args[0]; the UDF
    // materialises it into a 1-row array via `into_array`.
    #[test]
    fn invoke_scalar_string_input() {
        use datafusion::common::ScalarValue;
        let udf = Crc32Udf::new();
        let args = ScalarFunctionArgs {
            args: vec![ColumnarValue::Scalar(ScalarValue::Utf8(Some("MySQL".into())))],
            number_rows: 1,
            arg_fields: vec![],
            return_field: Arc::new(Field::new("out", DataType::Int64, true)),
            config_options: Arc::new(datafusion::config::ConfigOptions::new()),
        };
        let out = udf.invoke_with_args(args).unwrap();
        let arr = match out {
            ColumnarValue::Array(a) => a,
            _ => panic!("expected array"),
        };
        let arr = arr.as_any().downcast_ref::<Int64Array>().unwrap();
        assert_eq!(arr.value(0), 3_259_397_556);
    }
}
