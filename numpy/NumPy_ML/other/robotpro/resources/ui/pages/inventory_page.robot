*** Settings ***
Documentation    Page objects for the product list (/inventory.html) and a product's details page.

Resource         ../ui_common.robot


*** Variables ***
${INVENTORY_PATH}      /inventory.html
${PAGE_TITLE}          testid:title
${PRODUCT_NAME}        testid:inventory-item-name
${PRODUCT_PRICE}       testid:inventory-item-price
${SORT_DROPDOWN}       testid:product-sort-container
${BACK_TO_PRODUCTS}    testid:back-to-products


*** Keywords ***
Inventory Page Should Be Open
    Wait Until Location Contains    ${INVENTORY_PATH}
    Element Text Should Be    ${PAGE_TITLE}    Products

Get Product Names
    ${names}=    Get Element Texts    ${PRODUCT_NAME}
    RETURN    ${names}

Get Product Prices
    ${texts}=    Get Element Texts    ${PRODUCT_PRICE}
    RETURN    ${{ [float(text.lstrip('$')) for text in $texts] }}

Sort Products By
    [Documentation]    Option values: az, za, lohi, hilo.
    [Arguments]    ${option}
    Select From List By Value    ${SORT_DROPDOWN}    ${option}

Add Product To Cart
    [Arguments]    ${name}
    ${slug}=    Product Slug    ${name}
    Click When Ready    testid:add-to-cart-${slug}
    Wait Until Element Is Visible    testid:remove-${slug}

Remove Product From Inventory Page
    [Arguments]    ${name}
    ${slug}=    Product Slug    ${name}
    Click When Ready    testid:remove-${slug}
    Wait Until Element Is Visible    testid:add-to-cart-${slug}

Open Product Details
    [Arguments]    ${name}
    Click When Ready    xpath://*[@data-test="inventory-item-name" and normalize-space()="${name}"]
    Wait Until Element Is Visible    ${BACK_TO_PRODUCTS}

Product Details Should Show
    [Arguments]    ${name}    ${price: float}
    Element Text Should Be    ${PRODUCT_NAME}    ${name}
    ${text}=    Get Text    ${PRODUCT_PRICE}
    ${shown}=    Price To Number    ${text}
    Should Be Equal As Numbers    ${shown}    ${price}

Back To Products
    Click When Ready    ${BACK_TO_PRODUCTS}
    Inventory Page Should Be Open
