*** Settings ***
Documentation     Latency budgets, timeouts and status-code handling.
...               Uses DummyJSON's ?delay=<ms> parameter and its /http/<status> mock endpoint.

Resource          ../../resources/api/api_common.robot

Suite Setup       Start API Session
Suite Teardown    Close All Api Sessions


*** Test Cases ***
Key Endpoints Meet The Latency Budget
    [Tags]    performance    DJ-401
    [Template]    Endpoint Should Respond Within Budget
    /products/1
    /products/category/laptops
    /carts/1
    /users/1

Slow Response Is Cut Off By The Client Timeout
    [Tags]    negative    DJ-402
    VAR    &{params}    delay=3000
    Run Keyword And Expect Error    *timed out after*
    ...    Send Request    GET    /products/1    params=${params}    timeout=1    alias=no_retry

Delayed Response Within The Timeout Still Succeeds
    [Tags]    DJ-403
    VAR    &{params}    delay=1000
    ${response}=    Send Request    GET    /products/1    params=${params}
    Should Be True    ${response.elapsed.total_seconds()} >= 1

Status Codes Are Passed Through Unchanged
    [Tags]    negative    DJ-404
    [Template]    Mocked Status Should Be Returned
    200
    400
    404
    500
    503


*** Keywords ***
Endpoint Should Respond Within Budget
    [Arguments]    ${path}
    ${response}=    Send Request    GET    ${path}
    Response Time Should Be Below    ${response}    ${API_SLA_MS}

Mocked Status Should Be Returned
    [Documentation]    Uses the no_retry session, so a 5xx comes back as it is instead of being retried.
    [Arguments]    ${status}
    ${response}=    Send Request    GET    /http/${status}/robotpro    expected_status=${status}    alias=no_retry
    Should Be Equal As Integers    ${response.status_code}    ${status}
