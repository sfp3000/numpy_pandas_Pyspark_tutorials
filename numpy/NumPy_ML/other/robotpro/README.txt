ROBOTPRO - ROBOT FRAMEWORK TEST AUTOMATION
==========================================

Browser and API acceptance tests built the way production test teams structure them:
layered keywords, page objects, Python core libraries, environment configuration, CI,
Docker / Selenium Grid, parallel runs, retries, quarantine and failure evidence.

  System under test   What                                   How
  ------------------  -------------------------------------  -------------------------------
  UI                  SauceDemo shop  www.saucedemo.com      SeleniumLibrary + BrowserManager
  API                 DummyJSON       dummyjson.com          requests-based ApiClient library

46 tests: UI 23 (6 of them generated from a CSV file), API 23.
Verified passing on Windows with Python 3.11, Robot Framework 7.5.1, SeleniumLibrary 6.9,
headless Chrome 159, both serially and with 4 parallel processes.


1. ARCHITECTURE
---------------
Each layer only calls the layer directly below it.

  tests/            WHAT is tested. Business language, tags, data. No locators, no URLs.
     |
  resources/*/flows BUSINESS KEYWORDS. "Open Shop As", "Check Out As Customer", Gherkin steps.
     |
  resources/*/pages PAGE OBJECTS / API RESOURCES. Locators and one keyword per user action
     |              (UI), one keyword per endpoint (API).
     |
  libraries/        PYTHON CORE. Browser start-up, smart clicks, HTTP client, schema checks,
                    test data, assertions. Anything that is awkward to write in Robot syntax.

Why: when the web page changes, only one page object changes; when a business rule changes,
only one flow keyword changes; tests stay readable by non-programmers.


2. PROJECT LAYOUT
-----------------
robotpro/
  run.py                        the runner (environments, browsers, Grid, parallel, retries)
  requirements.txt              runtime dependencies
  requirements-dev.txt          + robocop (Robot lint/format) and ruff (Python lint)
  pyproject.toml                lint and format settings
  config/
    settings.py                 variable file: merges the YAML files below + env vars
    environments/base.yaml      shared defaults (URLs, users, timeouts, budgets)
    environments/qa.yaml        QA overrides (default environment)
    environments/prod.yaml      production overrides (read-only runs)
    quarantine.yaml             known-broken tests to skip, with reason and ticket
    profiles/*.args             argument files for plain `robot` runs
  libraries/
    BrowserManager.py           browser start (local/Grid, headless, Chrome/Firefox/Edge),
                                testid: locator strategy, Click When Ready, failure evidence
    ApiClient.py                HTTP sessions, retries with backoff, bearer auth, request/
                                response logging with secrets masked, status + schema checks
    DataFactory.py              Faker test data with a logged, repeatable seed
    CustomAssertions.py         Numbers Should Be Close, List Should Be Sorted, ...
  listeners/SlowTestListener.py tags tests slower than a threshold as "slow"
  modifiers/Quarantine.py       pre-run modifier that skips quarantined tests
  tools/results_summary.py      console + JSON + GitHub summary from output.xml
  resources/
    common.robot                settings + libraries every suite needs
    ui/ui_common.robot          browser session, reset between tests, helpers
    ui/components/header.robot  menu and cart badge (shared by all pages)
    ui/pages/*.robot            login, inventory, cart, checkout page objects
    ui/flows/shopping.robot     business keywords
    ui/flows/checkout_steps.robot  Given/When/Then steps
    api/api_common.robot        API sessions and shared checks
    api/*_api.robot             auth, products, carts endpoints
  data/
    ui/invalid_logins.csv       DataDriver input (one test per row)
    api/schemas/*.json          JSON schemas (contract tests)
  tests/
    __init__.robot              root: run metadata, default test timeout
    ui/   authentication, login_validation (DataDriver), inventory, cart, checkout
    api/  auth, products, product_management, carts, resilience
  docker/                       Dockerfile + docker-compose.yml (Selenium Grid)
  .github/workflows/robot-tests.yml   CI pipeline
  results/                      created by runs (git-ignored)


3. SETUP (Windows, PowerShell)
------------------------------
Use a virtual environment so nothing is installed into C:\Python311.

  cd C:\saad\claude\robotpro
  C:\Python311\python.exe -m venv .venv
  .\.venv\Scripts\Activate.ps1
  pip install -r requirements-dev.txt

Browsers: Chrome (or Firefox/Edge) must be installed. Selenium Manager downloads the
matching driver automatically - see TROUBLESHOOTING about old drivers on PATH.


4. RUNNING
----------
  python run.py                                  everything, QA environment
  python run.py ui                               UI only        (or: api)
  python run.py api -i smoke                     by tag
  python run.py -t "Customer Can Complete*"      by test name
  python run.py ui --browser firefox --headless
  python run.py --parallel 4                     parallel processes (pabot)
  python run.py --retries 1                      retry each failed test once
  python run.py --rerun-failed                   rerun failures, merge into one report
  python run.py --env prod -i smoke              production smoke (no write tests)
  python run.py ui --remote http://localhost:4444   on Selenium Grid
  python run.py --dryrun                         syntax/keyword check only, ~2 seconds
  python run.py --open                           open report.html at the end

Results in results/: report.html (overview), log.html (every step, request, response and
screenshot), output.xml, xunit.xml (for CI dashboards), summary.json, evidence/ (page source
of failed UI tests).

Plain robot also works (the files import everything they need by relative path):
  robot --outputdir results tests
  robot --argumentfile config/profiles/smoke.args tests
  robot --variable UI_HEADLESS:True --include smoke tests

Docker + Selenium Grid (Chrome and Firefox nodes), no local browser needed:
  docker compose -f docker/docker-compose.yml up --build --abort-on-container-exit --exit-code-from tests
  Grid console while running: http://localhost:4444/ui

CI (GitHub Actions, .github/workflows/robot-tests.yml):
  1. quality: robocop lint, robocop format check, ruff, dry run
  2. test matrix: API on Chrome, UI on Chrome, UI on Firefox, in parallel, with retries;
     pull requests run smoke tests only, pushes/nightly run everything
  3. report: merges all results into one report.html and writes a job summary table
  Secrets SAUCE_DEMO_PASSWORD / DUMMYJSON_PASSWORD are used if set in the repository.


5. CONFIGURATION
----------------
Settings come from config/environments/base.yaml, overridden by <env>.yaml
(--env or ROBOTPRO_ENV, default qa). YAML sections become variables:
  ui.base_url -> ${UI_BASE_URL}      api.sla_ms -> ${API_SLA_MS}

Override any single value without editing files:
  ROBOTPRO_<VARIABLE> environment variable     $env:ROBOTPRO_API_SLA_MS = "5000"
  --variable on the command line               robot --variable UI_BROWSER:firefox tests

Secrets: a YAML value "$env:NAME|default" is read from environment variable NAME.
The demo passwords are public, so they have defaults; a real project would drop the default.

Test data: DataFactory logs its random seed and shows it in the report metadata.
To reproduce a run's data exactly:  $env:ROBOTPRO_DATA_SEED = "123456"


6. TAGS
-------
  ui, api               added by the folder's __init__.robot
  smoke                 fast, most important checks (run on every pull request)
  critical              failure blocks a release
  negative, security    error paths, authentication/authorization
  contract              JSON schema checks of API responses
  data-driven, e2e, performance
  SD-###, DJ-###        requirement/ticket ids; the report links them to the tracker
                        (TRACKER_URL in run.py)
  skip-env:prod         not run in production (tests that write data)
  test:retry(1)         retried once by the RetryFailed listener before failing
  slow, quarantined     added automatically (listener / pre-run modifier)
  wip                   always excluded by run.py


7. HOW THE ADVANCED PIECES WORK
-------------------------------
testid: locators    SauceDemo marks elements with data-test="...". BrowserManager registers
                    a custom SeleniumLibrary locator strategy, so page objects write
                    testid:login-button instead of css:[data-test="login-button"].
Fast login          "Open Shop As" sets the app's session cookie instead of filling the login
                    form; only the authentication tests use the form. Saves seconds per test.
State reset         The test teardown clears cookies and localStorage instead of restarting
                    the browser: one browser per suite, a clean app per test.
Click When Ready    Waits for visible + enabled and retries clicks blocked by animations,
                    overlays or re-renders - the usual source of flaky UI tests.
Failure evidence    On a failed UI test: screenshot (embedded in log.html), URL, title,
                    browser console, and the page source saved under results/evidence/.
API logging         Every request/response is pretty-printed in log.html; Authorization,
                    password and token fields are masked as ***.
Retries (HTTP)      Automatic retries with exponential backoff on 429/5xx for GET/PUT/DELETE
                    (never POST/PATCH, which could create duplicates). The "no_retry" session
                    is for tests that must see errors exactly as returned.
Contract tests      JSON schemas check the fields the tests depend on; extra fields are
                    allowed so the API can grow without breaking the suite.
Quarantine          Add a test to config/quarantine.yaml with a reason and ticket: it is
                    skipped with that message instead of failing every build.
Retries (tests)     --retries N or the test:retry(N) tag (RetryFailed listener), or
                    --rerun-failed for a second pass merged into one report.


8. ADDING A TEST
----------------
1. New page or endpoint? Add locators + action keywords to resources/ui/pages/ or a keyword
   per endpoint to resources/api/*_api.robot. Locators never go in test files.
2. Reusable journey? Add a business keyword to resources/ui/flows/.
3. Write the test in tests/ in business language, with tags (smoke? negative? ticket id).
4. Writes data? Tag it skip-env:prod.
5. Check before pushing:
     robocop check        lint Robot files
     robocop format       apply the house formatting
     ruff check .         lint Python
     python run.py --dryrun


9. TROUBLESHOOTING
------------------
"SessionNotCreatedException ... chromedriver version (114) ... might not be compatible"
    An old chromedriver.exe on PATH wins over Selenium Manager. On this PC it is
    c:\saad\bin\chromedriver.exe. Delete or rename it (or remove that folder from PATH) and
    Selenium will download the right driver by itself.
Everything fails under --parallel with "No module named ..."
    Already handled: run.py starts pabot's workers with the same Python. If you call pabot
    yourself, activate the virtual environment first.
DummyJSON or SauceDemo slow or down
    These are public demo services. Raise api.timeout / api.sla_ms in the environment file,
    or use --retries 1.
