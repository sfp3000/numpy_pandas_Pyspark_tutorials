"""Browser keywords on top of SeleniumLibrary.

- Open Application Browser: Chrome, Firefox or Edge, on this machine or on Selenium Grid,
  headless or not, with options tuned for test runs.
- The testid: locator strategy, so page objects write testid:login-button for
  [data-test="login-button"].
- Click When Ready: waits for an element and retries a click that an animation, overlay or
  re-render got in the way of.
- Capture Failure Evidence: screenshot, URL, page source and browser console of a failed test.
"""

from __future__ import annotations

import html
import re
import time
from pathlib import Path

from robot.api import logger
from robot.api.deco import keyword, library
from robot.libraries.BuiltIn import BuiltIn
from robot.utils import timestr_to_secs
from selenium import webdriver
from selenium.common.exceptions import (
    ElementClickInterceptedException,
    ElementNotInteractableException,
    StaleElementReferenceException,
)
from selenium.webdriver.common.by import By
from SeleniumLibrary.errors import ElementNotFound

SUPPORTED_BROWSERS = ("chrome", "firefox", "edge")
TEST_ID_ATTRIBUTE = "data-test"
RETRYABLE_CLICK_ERRORS = (
    ElementClickInterceptedException,
    ElementNotInteractableException,
    StaleElementReferenceException,
    ElementNotFound,
)


@library(scope="GLOBAL")
class BrowserManager:
    def __init__(self):
        self._test_id_strategy_registered = False

    @property
    def _sl(self):
        return BuiltIn().get_library_instance("SeleniumLibrary")

    @keyword
    def open_application_browser(
        self,
        url: str,
        browser: str = "chrome",
        headless: bool = False,
        remote_url: str | None = None,
        window_size: str = "1920x1080",
    ):
        """Opens ``browser`` at ``url``. Give ``remote_url`` to run on Selenium Grid.

        Selenium Manager (Selenium 4.6+) downloads a matching driver for local runs.
        """
        browser = browser.lower()
        if browser not in SUPPORTED_BROWSERS:
            raise ValueError(f"Unsupported browser '{browser}'. Use one of: {', '.join(SUPPORTED_BROWSERS)}")
        width, height = (int(part) for part in window_size.lower().split("x"))
        options = self._options(browser, headless, width, height)
        self._sl.open_browser(url, browser, remote_url=remote_url or False, options=options)
        self._register_test_id_strategy()
        where = f"Selenium Grid at {remote_url}" if remote_url else "this machine"
        logger.info(f"Opened {browser}{' (headless)' if headless else ''} on {where}: {url}")

    @keyword
    def find_elements_by_test_id(self, parent, criteria, tag=None, constraints=None):
        """Implements the ``testid:`` locator strategy. Not meant to be called from tests."""
        return parent.find_elements(By.CSS_SELECTOR, f'[{TEST_ID_ATTRIBUTE}="{criteria}"]')

    @keyword
    def click_when_ready(self, locator: str, timeout: str | None = None):
        """Waits until the element is visible and enabled, then clicks it.

        Retries while another element covers it for a moment or the page re-renders it,
        up to ``timeout`` (default: the SeleniumLibrary timeout).
        """
        deadline = time.monotonic() + (timestr_to_secs(timeout) if timeout else self._sl.timeout)
        while True:
            try:
                element = self._sl.find_element(locator)
                if element.is_displayed() and element.is_enabled():
                    element.click()
                    return
                problem = "element is not visible and enabled"
            except RETRYABLE_CLICK_ERRORS as error:
                problem = str(error).splitlines()[0]
            if time.monotonic() > deadline:
                raise AssertionError(f"Could not click '{locator}': {problem}")
            time.sleep(0.2)

    @keyword
    def get_element_texts(self, locator: str) -> list[str]:
        """Returns the visible text of every element the locator matches (empty list if none)."""
        return [element.text.strip() for element in self._sl.find_elements(locator)]

    @keyword
    def capture_failure_evidence(self):
        """Logs a screenshot, the URL, title, page source and browser console. For test teardowns."""
        try:
            driver = self._sl.driver
        except Exception:  # no browser open, so nothing to capture
            logger.info("No browser open, no evidence to capture")
            return
        builtin = BuiltIn()
        output_dir = Path(builtin.get_variable_value("${OUTPUT DIR}"))
        test_name = builtin.get_variable_value("${TEST NAME}", "suite")
        stem = f"{re.sub(r'[^A-Za-z0-9_-]+', '_', test_name)[:60]}-{time.strftime('%H%M%S')}"
        evidence_dir = output_dir / "evidence"
        evidence_dir.mkdir(parents=True, exist_ok=True)
        source_file = evidence_dir / f"{stem}.html"
        source_file.write_text(driver.page_source, encoding="utf-8")
        self._sl.capture_page_screenshot()
        logger.info(
            f"URL: {html.escape(driver.current_url)}<br>Title: {html.escape(driver.title)}<br>"
            f'<a href="evidence/{source_file.name}">Page source at failure</a>',
            html=True,
        )
        console = self._console_messages(driver)
        if console:
            logger.info("Browser console:\n" + "\n".join(console))

    def _register_test_id_strategy(self):
        # persist=True keeps the strategy for the whole run, so it is registered only once.
        if not self._test_id_strategy_registered:
            self._sl.add_location_strategy("testid", "Find Elements By Test Id", persist=True)
            self._test_id_strategy_registered = True

    @staticmethod
    def _options(browser, headless, width, height):
        if browser == "firefox":
            options = webdriver.FirefoxOptions()
            if headless:
                options.add_argument("-headless")
            options.add_argument(f"--width={width}")
            options.add_argument(f"--height={height}")
            return options
        options = webdriver.EdgeOptions() if browser == "edge" else webdriver.ChromeOptions()
        if headless:
            options.add_argument("--headless=new")
        options.add_argument(f"--window-size={width},{height}")
        options.add_argument("--disable-dev-shm-usage")  # /dev/shm is tiny inside Docker containers
        options.add_argument("--disable-search-engine-choice-screen")
        # Stops the "password found in a data breach" dialog that covers the page after
        # logging in with a well-known demo password.
        options.add_experimental_option(
            "prefs",
            {
                "credentials_enable_service": False,
                "profile.password_manager_enabled": False,
                "profile.password_manager_leak_detection": False,
            },
        )
        log_capability = "ms:loggingPrefs" if browser == "edge" else "goog:loggingPrefs"
        options.set_capability(log_capability, {"browser": "ALL"})
        return options

    @staticmethod
    def _console_messages(driver):
        try:
            entries = driver.get_log("browser")
        except Exception:  # only Chromium-based browsers expose the console log
            return []
        return [f"{entry.get('level')}: {entry.get('message')}" for entry in entries]
