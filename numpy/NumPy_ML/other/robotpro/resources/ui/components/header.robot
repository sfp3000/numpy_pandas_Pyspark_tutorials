*** Settings ***
Documentation    Header component shown on every page after login: menu and cart.

Resource         ../ui_common.robot


*** Variables ***
${MENU_BUTTON}    id:react-burger-menu-btn
${MENU_LOGOUT}    testid:logout-sidebar-link
${CART_LINK}      testid:shopping-cart-link
${CART_BADGE}     testid:shopping-cart-badge


*** Keywords ***
Log Out Via Menu
    Click When Ready    ${MENU_BUTTON}
    Wait Until Element Is Visible    ${MENU_LOGOUT}
    Click When Ready    ${MENU_LOGOUT}

Open Cart
    Click When Ready    ${CART_LINK}

Cart Badge Should Show
    [Documentation]    0 means the badge is not shown at all.
    [Arguments]    ${count: int}
    IF    $count == 0
        Page Should Not Contain Element    ${CART_BADGE}
    ELSE
        Element Text Should Be    ${CART_BADGE}    ${count}
    END
