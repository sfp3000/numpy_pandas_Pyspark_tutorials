*** Settings ***
Documentation    Session setup and checks shared by the API resources.

Resource         ../common.robot
Library          ${CURDIR}/../../libraries/ApiClient.py


*** Keywords ***
Start API Session
    [Documentation]    Creates two sessions: "dummyjson" (current, with automatic retries) and
    ...    "no_retry", for tests that check timeouts and error codes as they really come back.
    Create Api Session    no_retry    ${API_BASE_URL}    timeout=${API_TIMEOUT}    retries=0
    Create Api Session    dummyjson    ${API_BASE_URL}    timeout=${API_TIMEOUT}    retries=${API_RETRIES}

Fields Should Match
    [Documentation]    Every key of ``expected`` must have the same value in ``actual``.
    [Arguments]    ${actual}    ${expected}
    FOR    ${field}    ${value}    IN    &{expected}
        Should Be Equal    ${actual}[${field}]    ${value}    msg=Field "${field}" differs
    END
