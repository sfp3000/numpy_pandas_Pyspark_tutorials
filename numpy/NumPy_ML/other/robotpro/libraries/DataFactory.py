"""Test data keywords built on Faker.

Every run logs its seed and shows it in the report metadata. To get the same data again,
set data.seed in the environment file or ROBOTPRO_DATA_SEED=<seed>.
"""

from __future__ import annotations

import random

from faker import Faker
from robot.api import logger
from robot.api.deco import keyword, library

PRODUCT_CATEGORIES = ("beauty", "fragrances", "furniture", "groceries", "laptops", "smartphones")


@library(scope="GLOBAL")
class DataFactory:
    def __init__(self, seed: int | None = None, locale: str = "en_US"):
        self.seed = seed if seed is not None else random.SystemRandom().randrange(1_000_000)
        self._faker = Faker(locale)
        self._faker.seed_instance(self.seed)
        self._random = random.Random(self.seed)
        logger.info(f"Test data seed: {self.seed}")

    @keyword
    def get_data_seed(self) -> int:
        return self.seed

    @keyword
    def generate_checkout_customer(self) -> dict:
        return {
            "first_name": self._faker.first_name(),
            "last_name": self._faker.last_name(),
            "postal_code": self._faker.postcode(),
        }

    @keyword
    def generate_product_payload(self, category: str | None = None) -> dict:
        return {
            "title": f"{self._faker.color_name()} {self._faker.word().title()} {self._random.randint(100, 999)}",
            "description": self._faker.sentence(nb_words=12),
            "category": category or self._random.choice(PRODUCT_CATEGORIES),
            "price": round(self._random.uniform(1, 500), 2),
            "stock": self._random.randint(0, 200),
            "brand": self._faker.company(),
        }

    @keyword
    def generate_cart_items(self, count: int = 2, max_product_id: int = 100) -> list[dict]:
        """Returns ``count`` cart lines with distinct product ids and quantities from 1 to 5."""
        product_ids = self._random.sample(range(1, max_product_id + 1), count)
        return [{"id": product_id, "quantity": self._random.randint(1, 5)} for product_id in product_ids]
