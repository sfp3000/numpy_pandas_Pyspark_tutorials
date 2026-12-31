*** Settings ***
Documentation    Keywords for the /carts endpoints.

Resource         api_common.robot


*** Keywords ***
Get Cart
    [Arguments]    ${cart_id}
    ${response}=    Send Request    GET    /carts/${cart_id}
    RETURN    ${response.json()}

Get Carts Of User
    [Arguments]    ${user_id}
    ${response}=    Send Request    GET    /carts/user/${user_id}
    RETURN    ${response.json()}[carts]

Add Cart
    [Arguments]    ${user_id}    ${items}
    VAR    &{body}    userId=${user_id}    products=${items}
    ${response}=    Send Request    POST    /carts/add    body=${body}
    RETURN    ${response.json()}

Cart Totals Should Add Up
    [Documentation]    Business rules: line total = price x quantity, cart total = sum of line totals,
    ...    totalQuantity and totalProducts match the lines, and discounts never raise the price.
    [Arguments]    ${cart}
    Response Should Match Schema    ${cart}    cart.json
    VAR    ${sum_of_lines}    ${0}
    VAR    ${sum_of_quantities}    ${0}
    FOR    ${line}    IN    @{cart}[products]
        Numbers Should Be Close    ${line}[total]    ${{ $line['price'] * $line['quantity'] }}    tolerance=0.05
        ${sum_of_lines}=    Evaluate    $sum_of_lines + $line['total']
        ${sum_of_quantities}=    Evaluate    $sum_of_quantities + $line['quantity']
    END
    Numbers Should Be Close    ${cart}[total]    ${sum_of_lines}    tolerance=0.05
    Should Be Equal As Integers    ${cart}[totalQuantity]    ${sum_of_quantities}
    Length Should Be    ${cart}[products]    ${cart}[totalProducts]
    Should Be True    ${cart}[discountedTotal] <= ${cart}[total]
