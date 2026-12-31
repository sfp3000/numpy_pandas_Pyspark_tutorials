*** Settings ***
Documentation     Creating, updating and deleting products. DummyJSON simulates writes: it answers
...               as if it saved the change, but the catalogue never actually changes.
...               Tagged skip-env:prod, so run.py leaves these tests out of production runs.

Resource          ../../resources/api/products_api.robot

Suite Setup       Start API Session
Suite Teardown    Close All Api Sessions

Test Tags         skip-env:prod


*** Test Cases ***
New Product Is Created With The Submitted Fields
    [Tags]    smoke    DJ-211
    ${payload}=    Generate Product Payload
    ${created}=    Add Product    ${payload}
    Should Be True    ${created}[id] > 0
    Fields Should Match    ${created}    ${payload}

Product Can Be Updated
    [Tags]    DJ-212
    [Template]    Update Should Return The Changed Fields
    PUT    title=Renamed by PUT
    PATCH    price=${19.99}
    PATCH    stock=${0}    description=Temporarily unavailable

Deleted Product Is Flagged As Deleted
    [Tags]    DJ-213
    ${deleted}=    Delete Product    1
    Should Be Equal As Integers    ${deleted}[id]    1
    Should Be True    ${deleted}[isDeleted]
    Should Not Be Empty    ${deleted}[deletedOn]


*** Keywords ***
Update Should Return The Changed Fields
    [Arguments]    ${method}    &{changes}
    ${updated}=    Update Product    1    ${changes}    method=${method}
    Should Be Equal As Integers    ${updated}[id]    1
    Fields Should Match    ${updated}    ${changes}
