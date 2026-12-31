*** Settings ***
Documentation     Product catalogue: contract, pagination, field selection, search, filters,
...               sorting and errors. Read-only, so safe to run in every environment.

Resource          ../../resources/api/products_api.robot

Suite Setup       Start API Session
Suite Teardown    Close All Api Sessions


*** Test Cases ***
Product Details Match The Contract
    [Tags]    smoke    contract    DJ-201
    ${response}=    Get Product    1
    Response Should Match Schema    ${response}    product.json
    Response Time Should Be Below    ${response}    ${API_SLA_MS}
    VAR    ${product}    ${response.json()}
    Should Be Equal As Integers    ${product}[id]    1
    Should Be True    ${product}[price] > 0
    Should Be True    0 <= ${product}[rating] <= 5

Pagination Returns The Requested Slice
    [Tags]    contract    DJ-202
    [Template]    Page Should Contain The Requested Products
    # limit    skip
    10    0
    10    10
    5    100

Every Product Can Be Fetched Page By Page
    [Tags]    DJ-203
    ${products}    ${total}=    Get All Products    page_size=50
    Length Should Be    ${products}    ${total}
    ${ids}=    Evaluate    [product['id'] for product in $products]
    List Should Not Contain Duplicates    ${ids}

Select Returns Only The Requested Fields
    [Tags]    DJ-204
    ${page}=    Get Products Page    limit=5    select=title,price
    FOR    ${product}    IN    @{page}[products]
        ${fields}=    Get Dictionary Keys    ${product}
        Lists Should Be Equal    ${fields}    ${{ ['id', 'price', 'title'] }}
    END

Search Finds Matching Products
    [Tags]    DJ-205
    [Template]    Search Results Should Mention
    phone
    laptop
    mascara

Category Filter Returns Only That Category
    [Tags]    DJ-206
    [Template]    Category Should Contain Only Its Products
    smartphones
    laptops
    groceries

Products Can Be Sorted By Price
    [Tags]    DJ-207
    [Template]    Products Should Be Sorted By Price
    asc
    desc

Unknown Product Returns 404 With A Message
    [Tags]    negative    DJ-208
    [Template]    Product Lookup Should Fail
    0
    99999


*** Keywords ***
Page Should Contain The Requested Products
    [Arguments]    ${limit: int}    ${skip: int}
    ${page}=    Get Products Page    limit=${limit}    skip=${skip}
    Response Should Match Schema    ${page}    product_list.json
    Length Should Be    ${page}[products]    ${limit}
    Should Be Equal As Integers    ${page}[skip]    ${skip}
    Should Be Equal As Integers    ${page}[products][0][id]    ${{ $skip + 1 }}

Search Results Should Mention
    [Arguments]    ${term}
    ${products}=    Search Products    ${term}
    Should Not Be Empty    ${products}    No products found for "${term}"
    FOR    ${product}    IN    @{products}
        Item Should Mention    ${product}    ${term}    title    description    category    brand    tags
    END

Category Should Contain Only Its Products
    [Arguments]    ${category}
    ${products}=    Get Products In Category    ${category}
    Should Not Be Empty    ${products}
    FOR    ${product}    IN    @{products}
        Should Be Equal    ${product}[category]    ${category}
    END

Products Should Be Sorted By Price
    [Arguments]    ${order}
    ${page}=    Get Products Page    sortBy=price    order=${order}
    ${prices}=    Evaluate    [product['price'] for product in $page['products']]
    List Should Be Sorted    ${prices}    descending=${{ $order == 'desc' }}

Product Lookup Should Fail
    [Arguments]    ${product_id}
    ${response}=    Get Product    ${product_id}    expected_status=404
    Response Should Match Schema    ${response}    error.json
