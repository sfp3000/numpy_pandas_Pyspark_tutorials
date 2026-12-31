*** Settings ***
Documentation     Signing in and out.

Resource          ../../resources/ui/flows/shopping.robot

Suite Setup       Start Browser Session
Suite Teardown    End Browser Session
Test Teardown     Finish UI Test


*** Test Cases ***
Standard User Can Sign In
    [Tags]    smoke    critical    SD-101
    Log In Through The Form As    standard
    Inventory Page Should Be Open
    Cart Badge Should Show    0

User Can Sign Out From The Menu
    [Tags]    smoke    SD-102
    Open Shop As    standard
    Log Out Via Menu
    Login Page Should Be Open

Locked Out User Cannot Sign In
    [Tags]    negative    security    SD-103
    Log In Through The Form As    locked_out
    Login Error Should Be    Epic sadface: Sorry, this user has been locked out.

Login Error Can Be Dismissed
    [Tags]    SD-104
    Open Login Page
    Submit Login Form    ${EMPTY}    ${EMPTY}
    Login Error Should Be    Epic sadface: Username is required
    Dismiss Login Error

Protected Pages Require Sign In
    [Tags]    negative    security    SD-105
    Go To Path    ${INVENTORY_PATH}
    Login Error Should Be    Epic sadface: You can only access '${INVENTORY_PATH}' when you are logged in.

Slow User Still Signs In Within The Time Limit
    [Documentation]    performance_glitch_user is deliberately slow. The test:retry(1) tag makes the
    ...    RetryFailed listener run the test once more before it reports a failure.
    [Tags]    performance    SD-106    test:retry(1)
    [Timeout]    45 seconds
    Log In Through The Form As    performance_glitch
    Wait Until Location Contains    ${INVENTORY_PATH}    timeout=20s
    Inventory Page Should Be Open
