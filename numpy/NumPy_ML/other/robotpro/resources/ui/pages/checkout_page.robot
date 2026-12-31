*** Settings ***
Documentation    Page objects for the three checkout steps: customer details, overview, complete.

Resource         ../ui_common.robot


*** Variables ***
${CHECKOUT_DETAILS_PATH}     /checkout-step-one.html
${CHECKOUT_OVERVIEW_PATH}    /checkout-step-two.html
${CHECKOUT_COMPLETE_PATH}    /checkout-complete.html
${FIRST_NAME_INPUT}          testid:firstName
${LAST_NAME_INPUT}           testid:lastName
${POSTAL_CODE_INPUT}         testid:postalCode
${CONTINUE_BUTTON}           testid:continue
${CANCEL_BUTTON}             testid:cancel
${CHECKOUT_ERROR}            testid:error
${OVERVIEW_ITEM_PRICE}       testid:inventory-item-price
${SUBTOTAL_LABEL}            testid:subtotal-label
${TAX_LABEL}                 testid:tax-label
${TOTAL_LABEL}               testid:total-label
${FINISH_BUTTON}             testid:finish
${COMPLETE_HEADER}           testid:complete-header


*** Keywords ***
Fill Customer Details
    [Arguments]    ${first_name}    ${last_name}    ${postal_code}
    Wait Until Element Is Visible    ${FIRST_NAME_INPUT}
    Input Text    ${FIRST_NAME_INPUT}    ${first_name}
    Input Text    ${LAST_NAME_INPUT}    ${last_name}
    Input Text    ${POSTAL_CODE_INPUT}    ${postal_code}

Continue Checkout
    Click When Ready    ${CONTINUE_BUTTON}

Cancel Checkout
    Click When Ready    ${CANCEL_BUTTON}

Checkout Error Should Be
    [Arguments]    ${expected}
    Wait Until Element Is Visible    ${CHECKOUT_ERROR}
    Element Text Should Be    ${CHECKOUT_ERROR}    ${expected}

Get Order Summary
    [Documentation]    Returns the overview page amounts as numbers:
    ...    item_prices (list), subtotal, tax and total.
    Wait Until Location Contains    ${CHECKOUT_OVERVIEW_PATH}
    ${price_texts}=    Get Element Texts    ${OVERVIEW_ITEM_PRICE}
    ${item_prices}=    Evaluate    [float(text.lstrip('$')) for text in $price_texts]
    ${subtotal}=    Get Text    ${SUBTOTAL_LABEL}
    ${tax}=    Get Text    ${TAX_LABEL}
    ${total}=    Get Text    ${TOTAL_LABEL}
    VAR    &{summary}
    ...    item_prices=${item_prices}
    ...    subtotal=${{ float($subtotal.rsplit('$', 1)[1]) }}
    ...    tax=${{ float($tax.rsplit('$', 1)[1]) }}
    ...    total=${{ float($total.rsplit('$', 1)[1]) }}
    RETURN    ${summary}

Finish Order
    Click When Ready    ${FINISH_BUTTON}

Order Should Be Confirmed
    Wait Until Location Contains    ${CHECKOUT_COMPLETE_PATH}
    Element Text Should Be    ${COMPLETE_HEADER}    Thank you for your order!
