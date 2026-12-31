*** Settings ***
Documentation    Keywords for the /products endpoints.

Resource         api_common.robot


*** Keywords ***
Get Product
    [Arguments]    ${product_id}    ${expected_status}=200
    ${response}=    Send Request    GET    /products/${product_id}    expected_status=${expected_status}
    RETURN    ${response}

Get Products Page
    [Documentation]    Extra named arguments become query parameters, e.g. select=title,price
    ...    or sortBy=price order=desc.
    [Arguments]    ${limit}=30    ${skip}=0    &{query}
    VAR    &{params}    limit=${limit}    skip=${skip}    &{query}
    ${response}=    Send Request    GET    /products    params=${params}
    RETURN    ${response.json()}

Get All Products
    [Documentation]    Walks every page and returns the products and the total the API reports.
    [Arguments]    ${page_size: int}=50
    VAR    @{products}    @{EMPTY}
    VAR    ${skip}    ${0}
    WHILE    True    limit=100
        ${page}=    Get Products Page    limit=${page_size}    skip=${skip}    select=id
        Append To List    ${products}    @{page}[products]
        ${skip}=    Evaluate    $skip + $page_size
        IF    $skip >= $page['total']    BREAK
    END
    RETURN    ${products}    ${page}[total]

Search Products
    [Arguments]    ${term}
    VAR    &{params}    q=${term}
    ${response}=    Send Request    GET    /products/search    params=${params}
    RETURN    ${response.json()}[products]

Get Products In Category
    [Arguments]    ${category}
    ${response}=    Send Request    GET    /products/category/${category}
    RETURN    ${response.json()}[products]

Add Product
    [Arguments]    ${payload}
    ${response}=    Send Request    POST    /products/add    body=${payload}
    RETURN    ${response.json()}

Update Product
    [Arguments]    ${product_id}    ${changes}    ${method}=PUT
    ${response}=    Send Request    ${method}    /products/${product_id}    body=${changes}
    RETURN    ${response.json()}

Delete Product
    [Arguments]    ${product_id}
    ${response}=    Send Request    DELETE    /products/${product_id}
    RETURN    ${response.json()}
