*** Settings ***
Documentation    Page object for the cart (/cart.html).

Resource         ../ui_common.robot


*** Variables ***
${CART_PATH}             /cart.html
${CART_TITLE}            testid:title
${CART_ITEM_NAME}        testid:inventory-item-name
${CART_ITEM_QUANTITY}    testid:item-quantity
${CHECKOUT_BUTTON}       testid:checkout
${CONTINUE_SHOPPING}     testid:continue-shopping


*** Keywords ***
Cart Page Should Be Open
    Wait Until Location Contains    ${CART_PATH}
    Element Text Should Be    ${CART_TITLE}    Your Cart

Cart Should Contain Exactly
    [Arguments]    @{expected_names}
    ${names}=    Get Element Texts    ${CART_ITEM_NAME}
    Lists Should Be Equal    ${names}    ${expected_names}    ignore_order=True

Every Cart Quantity Should Be
    [Arguments]    ${expected}
    ${quantities}=    Get Element Texts    ${CART_ITEM_QUANTITY}
    FOR    ${quantity}    IN    @{quantities}
        Should Be Equal As Integers    ${quantity}    ${expected}
    END

Remove Product From Cart
    [Arguments]    ${name}
    ${slug}=    Product Slug    ${name}
    Click When Ready    testid:remove-${slug}
    Wait Until Page Does Not Contain Element    testid:remove-${slug}

Proceed To Checkout
    Click When Ready    ${CHECKOUT_BUTTON}

Continue Shopping
    Click When Ready    ${CONTINUE_SHOPPING}
