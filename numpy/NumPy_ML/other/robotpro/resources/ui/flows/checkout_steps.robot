*** Settings ***
Documentation    Gherkin steps for the checkout feature. Robot drops the Given/When/Then/And
...              prefix when it looks a step up, and the quoted parts are embedded arguments.

Resource         shopping.robot


*** Keywords ***
The customer has "${first}" and "${second}" in the cart
    Open Shop As    standard
    Add Products To Cart    ${first}    ${second}

The customer checks out with valid details
    ${customer}=    Generate Checkout Customer
    Check Out As Customer    ${customer}

The order summary shows the correct total
    ${summary}=    Get Order Summary
    Order Summary Should Add Up    ${summary}

The customer finishes the order
    Finish Order

The order is confirmed
    Order Should Be Confirmed

The cart is empty
    Cart Badge Should Show    0
