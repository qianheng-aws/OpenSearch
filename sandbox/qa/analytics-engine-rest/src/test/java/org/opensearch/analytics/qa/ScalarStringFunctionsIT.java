/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * The OpenSearch Contributors require contributions made to
 * this file be licensed under the Apache-2.0 license or a
 * compatible open source license.
 */

package org.opensearch.analytics.qa;

import org.opensearch.client.Request;
import org.opensearch.client.Response;

import java.io.IOException;
import java.util.List;
import java.util.Map;

/**
 * End-to-end coverage for string scalar functions routed PPL → CalciteRelNodeVisitor →
 * Substrait → DataFusion.
 *
 * <p>{@code crc32(field)} is the primary case today: Calcite emits
 * {@code SqlLibraryOperators.CRC32}, which {@code DataFusionFragmentConvertor} maps to the
 * {@code crc32} Substrait extension; datafusion-substrait resolves that at runtime to the
 * Rust UDF registered in {@code udf/crc32.rs}. Field references (not literals) defeat
 * Calcite's constant folder so the runtime path is actually exercised.
 *
 * <p>Uses {@code str0='FURNITURE'} on calcs row {@code key00} as the fixed input; reference
 * checksum sourced from {@code python3 -c "import zlib; print(zlib.crc32(b'FURNITURE'))"},
 * which implements the same IEEE 802.3 polynomial as MySQL's {@code CRC32} and the Rust
 * {@code crc32fast} crate — the three must agree byte-for-byte.
 */
public class ScalarStringFunctionsIT extends AnalyticsRestTestCase {

    private static final Dataset DATASET = new Dataset("calcs", "calcs");

    private static boolean dataProvisioned = false;

    private void ensureDataProvisioned() throws IOException {
        if (dataProvisioned == false) {
            DatasetProvisioner.provision(client(), DATASET);
            dataProvisioned = true;
        }
    }

    private String oneRow(String key) {
        return "source=" + DATASET.indexName + " | where key='" + key + "' | head 1 ";
    }

    /**
     * Column-valued CRC32. {@code str0='FURNITURE'} on row {@code key00}; reference checksum
     * {@code 0x229838DC = 580_895_836}. Uses a field reference so Calcite's
     * {@code ReduceExpressionsRule} can't fold the call away at plan time.
     */
    public void testCrc32Column() throws IOException {
        assertFirstRowLong(oneRow("key00") + "| eval v = crc32(str0) | fields v", 580_895_836L);
    }

    // ── helpers ─────────────────────────────────────────────────────────────

    private void assertFirstRowLong(String ppl, long expected) throws IOException {
        Object cell = firstRowFirstCell(ppl);
        assertTrue("Expected numeric result for query [" + ppl + "] but got: " + cell, cell instanceof Number);
        assertEquals("Value mismatch for query: " + ppl, expected, ((Number) cell).longValue());
    }

    private Object firstRowFirstCell(String ppl) throws IOException {
        Map<String, Object> response = executePpl(ppl);
        @SuppressWarnings("unchecked")
        List<List<Object>> rows = (List<List<Object>>) response.get("rows");
        assertNotNull("Response missing 'rows' for query: " + ppl, rows);
        assertTrue("Expected at least one row for query: " + ppl, rows.size() >= 1);
        return rows.get(0).get(0);
    }

    private Map<String, Object> executePpl(String ppl) throws IOException {
        ensureDataProvisioned();
        Request request = new Request("POST", "/_analytics/ppl");
        request.setJsonEntity("{\"query\": \"" + escapeJson(ppl) + "\"}");
        Response response = client().performRequest(request);
        return assertOkAndParse(response, "PPL: " + ppl);
    }
}
