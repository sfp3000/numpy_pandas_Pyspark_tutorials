*** Settings ***
Documentation     Checkout feature: a Gherkin scenario for the main journey, plus data-driven
...               checks of the order total and of the required customer fields.

Resource          ../../resources/ui/flows/checkout_steps.robot

Suite Setup       Start Browser Session
Suite Teardown    End Browser Session
Test Teardown     Finish UI Test


*** Test Cases ***
Customer Can Complete A Purchase
    [Tags]    smoke    critical    e2e    SD-401
    Given the customer has "Sauce Labs Backpack" and "Sauce Labs Bike Light" in the cart
    When the customer checks out with valid details
    Then the order summary shows the correct total
    When the customer finishes the order
    Then the order is confirmed
    And the cart is empty

Order Total Includes Tax For Any Basket
    [Tags]    SD-402
    [Template]    Order Total Should Be Correct For
    Sauce Labs Onesie
    Sauce Labs Fleece Jacket    Sauce Labs Bolt T-Shirt
    Sauce Labs Backpack    Sauce Labs Bike Light    Test.allTheThings() T-Shirt (Red)

Checkout Requires Customer Details
    [Tags]    negative    SD-403
    [Template]    Checkout Should Be Rejected
    # first name    last name    postal code    expected error
    ${EMPTY}    Doe    77001    Error: First Name is required
    Jane    ${EMPTY}    77001    Error: Last Name is required
    Jane    Doe    ${EMPTY}    Error: Postal Code is required

Cancelling Checkout Keeps The Cart
    [Tags]    SD-404
    Open Shop As    standard
    Add Products To Cart    Sauce Labs Backpack
    Open Cart
    Proceed To Checkout
    Cancel Checkout
    Cart Page Should Be Open
    Cart Should Contain Exactly    Sauce Labs Backpack


*** Keywords ***
Order Total Should Be Correct For
    [Documentation]    Each template row starts from an empty cart, so rows do not affect each other.
    [Arguments]    @{products}
    Open Shop As    standard
    Add Products To Cart    @{products}
    ${customer}=    Generate Checkout Customer
    Check Out As Customer    ${customer}
    ${summary}=    Get Order Summary
    Length Should Be    ${summary}[item_prices]    ${{ len($products) }}
    Order Summary Should Add Up    ${summary}
    [Teardown]    Reset Application State

Checkout Should Be Rejected
    [Arguments]    ${first_name}    ${last_name}    ${postal_code}    ${expected_error}
    Open Shop As    standard
    Go To Path    ${CHECKOUT_DETAILS_PATH}
    Fill Customer Details    ${first_name}    ${last_name}    ${postal_code}
    Continue Checkout
    Checkout Error Should Be    ${expected_error}
    [Teardown]    Reset Application State
