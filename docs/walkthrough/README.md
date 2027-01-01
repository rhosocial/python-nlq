# Web walkthrough screenshots

Captured on 2026-12-19 from a locally served NLQ portal (uvicorn on
`http://127.0.0.1:8000`) with:

- Keycloak OIDC login (scratch client and test user, removed afterwards);
- the SQLite operational store of NLQ;
- the GitHub Actions tracker test database as the target
  (`ghat_test` on `postgres-19.private-test.invalid`, `public` schema, read-only);
- an OpenRouter model for plan generation.

The UI language was Simplified Chinese because the browser negotiated `zh-CN`.

| File | Page | Shows |
|---|---|---|
| `overview.png` | `/` | Signed-in identity, scopes, links to the playground and executions |
| `admin-connections.png` | `/admin/connections` | Registration form and the stored connection list (credential as a fingerprint only) |
| `query-form.png` | `/query` | The one-question playground before submitting |
| `query-result.png` | `/query` | A real answer: `repository_count = 0` from the tracker database, with execution id, row count and truncation flag |
| `executions.png` | `/executions` | Own execution metadata list |
| `execution-detail.png` | `/executions/1` | Full metadata (binding, usage, cost, latency, plan/result hashes) and no result rows |
| `admin-executions.png` | `/admin/executions` | All principals' executions (admin scope) |
| `delegated-invalid.png` | `/delegated/not-a-real-token` | The terminal 410 page; it does not reveal whether the link ever existed |

## Findings from the walkthrough

0. (2027-01-01, real-HTTP walkthrough) An explicit `?lang=<tag>` query parameter on
   any page now overrides the language cookie and `Accept-Language` for that
   request (still falling back to `es` for `pt-BR` and to `en` for `de-DE`), so a
   page URL can carry its language without first visiting `/language`.
1. The connection registration form shows host/port/database/schema/user/password
   for every backend, including SQLite. Backend-specific fields should hide when
   they do not apply.
2. When the upstream model call failed, `/query` answered a bare
   `Internal Server Error` instead of the typed error page. The service error
   should be rendered like any other refusal.
3. The status badge wraps mid-word (`succeed` / `ed`) in narrow table columns;
   a non-breaking badge or a wider column fixes it.
4. The execution "latency" column is the query-loop latency (~77 ms here), not
   the model call. The label should say which one it is.
5. Registering a connection through the Web form requires a fresh step-up
   (`auth_time`); the page explains it and links to a forced re-login. That path
   works as designed.

No page duplicated content: earlier full-page captures that looked doubled are
a stitching artifact of fixed headers, confirmed by reading
`document.body.innerText` (each marker appears once).
