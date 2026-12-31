*** Settings ***
Documentation     Carts: totals must be consistent with their lines, and carts belong to their user.

Resource          ../../resources/api/carts_api.robot

Suite Setup       Start API Session
Suite Teardown    Close All Api Sessions


*** Test Cases ***
Cart Totals Are Consistent With Their Lines
    [Tags]    smoke    critical    DJ-301
    [Template]    Cart Should Add Up
    1
    2
    3

Carts Of A User Belong To That User
    [Tags]    DJ-302
    ${cart}=    Get Cart    1
    ${carts}=    Get Carts Of User    ${cart}[userId]
    Should Not Be Empty    ${carts}
    ${cart_ids}=    Evaluate    [item['id'] for item in $carts]
    List Should Contain Value    ${cart_ids}    ${cart}[id]
    FOR    ${item}    IN    @{carts}
        Should Be Equal As Integers    ${item}[userId]    ${cart}[userId]
    END

New Cart Counts The Submitted Items
    [Tags]    skip-env:prod    DJ-303
    ${items}=    Generate Cart Items    count=3
    ${cart}=    Add Cart    ${1}    ${items}
    Should Be Equal As Integers    ${cart}[totalProducts]    3
    ${expected_quantity}=    Evaluate    sum(item['quantity'] for item in $items)
    Should Be Equal As Integers    ${cart}[totalQuantity]    ${expected_quantity}
    ${expected_ids}=    Evaluate    sorted(item['id'] for item in $items)
    ${actual_ids}=    Evaluate    sorted(line['id'] for line in $cart['products'])
    Lists Should Be Equal    ${actual_ids}    ${expected_ids}


*** Keywords ***
Cart Should Add Up
    [Arguments]    ${cart_id}
    ${cart}=    Get Cart    ${cart_id}
    Cart Totals Should Add Up    ${cart}
