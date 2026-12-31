*** Settings ***
Documentation     Cart contents, removal and persistence.

Resource          ../../resources/ui/flows/shopping.robot

Suite Setup       Start Browser Session
Suite Teardown    End Browser Session
Test Setup        Open Shop As    standard
Test Teardown     Finish UI Test


*** Test Cases ***
Added Products Are Listed In The Cart
    [Tags]    smoke    SD-301
    Add Products To Cart    Sauce Labs Backpack    Sauce Labs Fleece Jacket
    Open Cart
    Cart Page Should Be Open
    Cart Should Contain Exactly    Sauce Labs Backpack    Sauce Labs Fleece Jacket
    Every Cart Quantity Should Be    1

Product Can Be Removed From The Cart
    [Tags]    SD-302
    Add Products To Cart    Sauce Labs Backpack    Sauce Labs Bike Light
    Open Cart
    Remove Product From Cart    Sauce Labs Backpack
    Cart Should Contain Exactly    Sauce Labs Bike Light
    Cart Badge Should Show    1

Cart Is Kept After A Page Reload
    [Documentation]    The cart lives in localStorage, so it survives a reload.
    [Tags]    SD-303
    Add Products To Cart    Sauce Labs Onesie
    Reload Page
    Cart Badge Should Show    1
    Open Cart
    Cart Should Contain Exactly    Sauce Labs Onesie
    Continue Shopping
    Inventory Page Should Be Open
