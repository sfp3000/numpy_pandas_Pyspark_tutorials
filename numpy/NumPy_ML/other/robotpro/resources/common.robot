*** Settings ***
Documentation    Settings and libraries every suite needs.
...              Variables come from config/settings.py (environment YAML files plus overrides).
...              The Variables import must stay first: the libraries below use its values.

Variables        ${CURDIR}/../config/settings.py
Library          Collections
Library          ${CURDIR}/../libraries/CustomAssertions.py
Library          ${CURDIR}/../libraries/DataFactory.py    seed=${DATA_SEED}


*** Keywords ***
Record Run Metadata
    [Documentation]    Shows the run settings on the front page of report.html and log.html.
    ${python}=    Evaluate    platform.python_version()    modules=platform
    ${robot}=    Evaluate    __import__('robot.version', fromlist=['VERSION']).VERSION
    ${seed}=    Get Data Seed
    Set Suite Metadata    Environment    ${ENV}    top=True
    Set Suite Metadata    Web app    ${UI_BASE_URL} on ${UI_BROWSER}    top=True
    Set Suite Metadata    API    ${API_BASE_URL}    top=True
    Set Suite Metadata    Data seed    ${seed}    top=True
    Set Suite Metadata    Versions    Robot Framework ${robot}, Python ${python}    top=True
