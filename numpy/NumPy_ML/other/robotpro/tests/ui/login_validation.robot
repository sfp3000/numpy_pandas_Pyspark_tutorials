*** Settings ***
Documentation     Data-driven login validation. The DataDriver library turns every row of
...               data/ui/invalid_logins.csv into its own test case, named by the first column,
...               with tags and documentation from the [Tags] and [Documentation] columns.

Library           DataDriver    file=${CURDIR}/../../data/ui/invalid_logins.csv    encoding=utf_8
Resource          ../../resources/ui/flows/shopping.robot

Suite Setup       Start Browser Session
Suite Teardown    End Browser Session
Test Teardown     Finish UI Test
Test Template     Login Should Be Rejected

Test Tags         negative    data-driven


*** Test Cases ***
Login as "${username}" is rejected    Default    UserData    Message


*** Keywords ***
Login Should Be Rejected
    [Arguments]    ${username}    ${password}    ${expected_error}
    Open Login Page
    Submit Login Form    ${username}    ${password}
    Login Error Should Be    ${expected_error}
    Login Page Should Be Open
