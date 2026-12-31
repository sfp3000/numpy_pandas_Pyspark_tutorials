*** Settings ***
Documentation    RobotPro acceptance tests.
...              UI: SauceDemo web shop (https://www.saucedemo.com).
...              API: DummyJSON REST API (https://dummyjson.com).

Resource         ../resources/common.robot

Suite Setup      Record Run Metadata
Test Timeout     3 minutes
