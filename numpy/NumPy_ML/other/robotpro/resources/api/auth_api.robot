*** Settings ***
Documentation    Keywords for the /auth endpoints (JWT login, current user, token refresh).

Resource         api_common.robot


*** Keywords ***
Log In Via API
    [Arguments]    ${username}=${API_USERNAME}    ${password}=${API_PASSWORD}    ${expected_status}=200
    VAR    &{credentials}    username=${username}    password=${password}    expiresInMins=${30}
    ${response}=    Send Request    POST    /auth/login    body=${credentials}
    ...    expected_status=${expected_status}
    RETURN    ${response}

Authenticate Session
    [Documentation]    Logs in as the configured API user and puts the access token on the
    ...    current session. Returns the login response body.
    ${response}=    Log In Via API
    Set Bearer Token    ${response.json()}[accessToken]
    RETURN    ${response.json()}

Get Current User
    [Arguments]    ${expected_status}=200
    ${response}=    Send Request    GET    /auth/me    expected_status=${expected_status}
    RETURN    ${response}

Refresh Tokens
    [Arguments]    ${refresh_token}
    VAR    &{body}    refreshToken=${refresh_token}    expiresInMins=${30}
    ${response}=    Send Request    POST    /auth/refresh    body=${body}
    RETURN    ${response}
