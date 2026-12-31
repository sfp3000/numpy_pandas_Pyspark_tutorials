*** Settings ***
Documentation     Authentication: JWT login, a protected endpoint and token refresh.

Resource          ../../resources/api/auth_api.robot

Suite Setup       Start API Session
Suite Teardown    Close All Api Sessions
Test Teardown     Clear Authentication


*** Test Cases ***
Valid Credentials Return Access And Refresh Tokens
    [Tags]    smoke    critical    contract    DJ-101
    ${response}=    Log In Via API
    Response Should Match Schema    ${response}    auth_login.json
    Should Be Equal    ${response.json()}[username]    ${API_USERNAME}
    Response Time Should Be Below    ${response}    ${API_SLA_MS}

Access Token Grants Access To The Current User
    [Tags]    smoke    security    DJ-102
    ${login}=    Authenticate Session
    ${response}=    Get Current User
    Should Be Equal As Integers    ${response.json()}[id]    ${login}[id]
    Should Be Equal    ${response.json()}[email]    ${login}[email]

Invalid Credentials Are Rejected
    [Tags]    negative    security    DJ-103
    [Template]    Login Should Fail With Status
    # username    password    status
    ${API_USERNAME}    wrong-password    400
    no_such_user    ${API_PASSWORD}    400
    ${EMPTY}    ${EMPTY}    400

Protected Endpoint Requires A Valid Token
    [Documentation]    Runs after other tests have logged in, so it also proves that
    ...    Clear Authentication (the test teardown) leaves no token or auth cookie behind.
    [Tags]    negative    security    DJ-104
    Get Current User    expected_status=401
    Set Bearer Token    not-a-real-token
    Get Current User    expected_status=401

Refresh Token Issues A Working Access Token
    [Tags]    security    DJ-105
    ${login}=    Authenticate Session
    ${response}=    Refresh Tokens    ${login}[refreshToken]
    Set Bearer Token    ${response.json()}[accessToken]
    ${me}=    Get Current User
    Should Be Equal As Integers    ${me.json()}[id]    ${login}[id]


*** Keywords ***
Login Should Fail With Status
    [Arguments]    ${username}    ${password}    ${status}
    ${response}=    Log In Via API    ${username}    ${password}    expected_status=${status}
    Response Should Match Schema    ${response}    error.json
