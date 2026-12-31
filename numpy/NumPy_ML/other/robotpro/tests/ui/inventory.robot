*** Settings ***
Documentation     Product list: contents, sorting, product details and the cart badge.

Resource          ../../resources/ui/flows/shopping.robot

Suite Setup       Start Browser Session
Suite Teardown    End Browser Session
Test Setup        Open Shop As    standard
Test Teardown     Finish UI Test


*** Test Cases ***
Catalogue Shows Six Distinct Products
    [Tags]    smoke    SD-201
    ${names}=    Get Product Names
    Length Should Be    ${names}    6
    List Should Not Contain Duplicates    ${names}
    ${prices}=    Get Product Prices
    FOR    ${price}    IN    @{prices}
        Should Be True    ${price} > 0
    END

Products Can Be Sorted
    [Tags]    SD-202
    [Template]    Sorting Should Order Products
    # option    field    descending
    az    name    ${False}
    za    name    ${True}
    lohi    price    ${False}
    hilo    price    ${True}

Product Details Match The Catalogue
    [Tags]    SD-203
    ${names}=    Get Product Names
    ${prices}=    Get Product Prices
    FOR    ${name}    ${price}    IN ZIP    ${names}    ${prices}
        Open Product Details    ${name}
        Product Details Should Show    ${name}    ${price}
        Back To Products
    END

Cart Badge Counts Added Products
    [Tags]    smoke    SD-204
    Cart Badge Should Show    0
    Add Product To Cart    Sauce Labs Backpack
    Cart Badge Should Show    1
    Add Product To Cart    Sauce Labs Onesie
    Cart Badge Should Show    2
    Remove Product From Inventory Page    Sauce Labs Backpack
    Cart Badge Should Show    1


*** Keywords ***
Sorting Should Order Products
    [Arguments]    ${option}    ${field}    ${descending: bool}
    Sort Products By    ${option}
    IF    $field == 'name'
        ${values}=    Get Product Names
    ELSE
        ${values}=    Get Product Prices
    END
    List Should Be Sorted    ${values}    descending=${descending}
