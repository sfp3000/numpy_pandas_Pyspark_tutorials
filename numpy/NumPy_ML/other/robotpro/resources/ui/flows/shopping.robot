*** Settings ***
Documentation    Business-level keywords that combine page objects into user journeys.
...              Test suites import this file (or checkout_steps.robot) and nothing below it.

Resource         ../components/header.robot
Resource         ../pages/login_page.robot
Resource         ../pages/inventory_page.robot
Resource         ../pages/cart_page.robot
Resource         ../pages/checkout_page.robot


*** Keywords ***
Open Shop As
    [Documentation]    Starts a logged-in session without the login form by setting the
    ...    session cookie the app uses. Tests about login itself use the form instead.
    [Arguments]    ${user}=standard
    Go To    ${UI_BASE_URL}
    Add Cookie    session-username    ${UI_USERS}[${user}]
    Go To Path    ${INVENTORY_PATH}
    Inventory Page Should Be Open

Log In Through The Form As
    [Documentation]    ``user`` is a key of ui.users in the environment file, e.g. standard.
    [Arguments]    ${user}=standard
    Open Login Page
    Submit Login Form    ${UI_USERS}[${user}]    ${UI_PASSWORD}

Add Products To Cart
    [Arguments]    @{names}
    FOR    ${name}    IN    @{names}
        Add Product To Cart    ${name}
    END

Check Out As Customer
    [Documentation]    From any page with the header: cart, customer details, overview.
    [Arguments]    ${customer}
    Open Cart
    Proceed To Checkout
    Fill Customer Details    ${customer}[first_name]    ${customer}[last_name]    ${customer}[postal_code]
    Continue Checkout

Order Summary Should Add Up
    [Documentation]    Business rule: subtotal = sum of prices, tax = subtotal x UI_TAX_RATE
    ...    rounded to cents, total = subtotal + tax.
    [Arguments]    ${summary}
    ${expected_subtotal}=    Evaluate    round(sum($summary['item_prices']), 2)
    Numbers Should Be Close    ${summary}[subtotal]    ${expected_subtotal}
    ${expected_tax}=    Evaluate    round($summary['subtotal'] * $UI_TAX_RATE, 2)
    Numbers Should Be Close    ${summary}[tax]    ${expected_tax}
    Numbers Should Be Close    ${summary}[total]    ${{ $summary['subtotal'] + $summary['tax'] }}
