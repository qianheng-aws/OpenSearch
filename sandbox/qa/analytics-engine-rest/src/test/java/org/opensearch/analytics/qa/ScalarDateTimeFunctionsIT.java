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
 * End-to-end coverage for date/time scalar functions routed PPL → CalciteRelNodeVisitor →
 * Substrait → DataFusion. Fixed input row is calcs {@code key00} with
 * {@code date0='2004-04-15'} and {@code datetime0='2004-07-09T10:17:35Z'}.
 *
 * <p>Two representative cases:
 * <ul>
 *   <li>{@link #testYear()} — YAML alias with literal-arg injection
 *       ({@code YEAR(ts) → date_part('year', ts)}).</li>
 *   <li>{@link #testConvertTz()} — custom Rust UDF registered with DataFusion
 *       ({@code convert_tz(ts, from_tz, to_tz)}).</li>
 * </ul>
 */
public class ScalarDateTimeFunctionsIT extends AnalyticsRestTestCase {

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

    /** {@code year(date0)} on row {@code key00} (date0='2004-04-15') → 2004. */
    public void testYear() throws IOException {
        assertFirstRowLong(oneRow("key00") + "| eval v = year(date0) | fields v", 2004L);
    }

    /**
     * {@code convert_tz} shifts the timestamp from UTC to +10:00 and {@code unix_timestamp}
     * converts the result to seconds. Row {@code key00} datetime0=2004-07-09T10:17:35Z
     * (unix 1_089_368_255); shifted to +10:00 adds 10h = 1_089_404_255.
     *
     * <p>ConvertTzAdapter rewrites PPL's bespoke CONVERT_TZ to our locally-declared
     * {@code SqlFunction("convert_tz")} whose Sig lives in ADDITIONAL_SCALAR_SIGS;
     * UnixTimestampAdapter does the same for to_unixtime. Isthmus resolves both, DataFusion
     * runs convert_tz via the Rust UDF and to_unixtime natively.
     */
    public void testConvertTz() throws IOException {
        assertFirstRowLong(
            oneRow("key00") + "| eval v = unix_timestamp(convert_tz(datetime0, '+00:00', '+10:00')) | fields v",
            1_089_404_255L
        );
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
