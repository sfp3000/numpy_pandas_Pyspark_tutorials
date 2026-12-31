*** Settings ***
Documentation    Page object for the login page (/). Locators are variables, actions are keywords,
...              so a change to the page is fixed in this file only.

Resource         ../ui_common.robot


*** Variables ***
${LOGIN_USERNAME}       testid:username
${LOGIN_PASSWORD}       testid:password
${LOGIN_BUTTON}         testid:login-button
${LOGIN_ERROR}          testid:error
${LOGIN_ERROR_CLOSE}    testid:error-button


*** Keywords ***
Open Login Page
    Go To    ${UI_BASE_URL}
    Wait Until Element Is Visible    ${LOGIN_BUTTON}

Submit Login Form
    [Arguments]    ${username}    ${password}
    Input Text    ${LOGIN_USERNAME}    ${username}
    Input Password    ${LOGIN_PASSWORD}    ${password}
    Click When Ready    ${LOGIN_BUTTON}

Login Page Should Be Open
    Wait Until Element Is Visible    ${LOGIN_BUTTON}
    Location Should Be    ${UI_BASE_URL}/

Login Error Should Be
    [Arguments]    ${expected}
    Wait Until Element Is Visible    ${LOGIN_ERROR}
    Element Text Should Be    ${LOGIN_ERROR}    ${expected}

Dismiss Login Error
    Click When Ready    ${LOGIN_ERROR_CLOSE}
    Wait Until Page Does Not Contain Element    ${LOGIN_ERROR}
