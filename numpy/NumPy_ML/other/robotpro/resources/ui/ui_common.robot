*** Settings ***
Documentation    Browser session handling shared by every UI suite.
...              run_on_failure is off because Finish UI Test captures richer evidence
...              (screenshot, URL, page source, console) once per failed test.

Resource         ../common.robot
Library          SeleniumLibrary    timeout=10s    implicit_wait=0s    run_on_failure=Nothing
...                  screenshot_root_directory=EMBED
Library          ${CURDIR}/../../libraries/BrowserManager.py


*** Keywords ***
Start Browser Session
    [Documentation]    Opens the browser described by the UI_* settings.
    Open Application Browser    ${UI_BASE_URL}    browser=${UI_BROWSER}    headless=${UI_HEADLESS}
    ...    remote_url=${UI_REMOTE_URL}    window_size=${UI_WINDOW_SIZE}
    Set Selenium Timeout    ${UI_TIMEOUT}

End Browser Session
    Close All Browsers

Finish UI Test
    [Documentation]    Test teardown: evidence for a failed test, then a clean state for the next one.
    Run Keyword If Test Failed    Capture Failure Evidence
    TRY
        Reset Application State
    EXCEPT    AS    ${error}
        Log    Could not reset the application: ${error}    WARN
    END

Reset Application State
    [Documentation]    Fast reset between tests: the session lives in a cookie and the cart in
    ...    localStorage, so clearing both is the same as a fresh browser, only quicker.
    Go To    ${UI_BASE_URL}
    Delete All Cookies
    Execute Javascript    window.localStorage.clear();

Go To Path
    [Arguments]    ${path}
    Go To    ${UI_BASE_URL}${path}

Product Slug
    [Documentation]    Turns a product name into the form used in its data-test ids:
    ...    "Sauce Labs Backpack" -> "sauce-labs-backpack".
    [Arguments]    ${name}
    RETURN    ${{ $name.lower().replace(' ', '-') }}

Price To Number
    [Documentation]    "$29.99" or "Item total: $29.99" -> 29.99
    [Arguments]    ${text}
    RETURN    ${{ float($text.rsplit('$', 1)[1]) }}
