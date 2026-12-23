"""Deterministic DuckDB analytical warehouse builder for Thai tourism and economic data."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path

import duckdb

from thai_nl2sql_analyst.config import DEFAULT_DB_PATH, Settings


@dataclass(frozen=True)
class ProvinceSpec:
    """Static profile and simulation weights for a Thai province."""

    province_id: int
    name_th: str
    name_en: str
    region: str
    population: int
    area_km2: float
    base_domestic: int
    base_foreign: int
    peak_months: tuple[int, ...]
    gpp_m_thb: float
    avg_income_thb: int


PROVINCES: tuple[ProvinceSpec, ...] = (
    ProvinceSpec(
        1,
        "กรุงเทพมหานคร",
        "Bangkok",
        "Central",
        5471588,
        1568.7,
        2_100_000,
        1_950_000,
        (11, 12, 1, 2),
        5_850_000,
        41_500,
    ),
    ProvinceSpec(2, "ภูเก็ต", "Phuket", "South", 418785, 543.0, 320_000, 880_000, (11, 12, 1, 2, 3), 265_000, 34_200),
    ProvinceSpec(
        3, "เชียงใหม่", "Chiang Mai", "North", 1797074, 20107.0, 680_000, 310_000, (11, 12, 1, 2), 295_000, 26_800
    ),
    ProvinceSpec(4, "ชลบุรี", "Chonburi", "East", 1609369, 4363.0, 950_000, 620_000, (12, 1, 4, 11), 1_120_000, 33_400),
    ProvinceSpec(5, "กระบี่", "Krabi", "South", 480012, 4708.5, 210_000, 390_000, (11, 12, 1, 2, 3), 118_000, 27_100),
    ProvinceSpec(
        6, "สุราษฎร์ธานี", "Surat Thani", "South", 1074285, 12891.5, 340_000, 360_000, (1, 2, 7, 8, 12), 235_000, 28_600
    ),
    ProvinceSpec(
        7, "ขอนแก่น", "Khon Kaen", "Northeast", 1779373, 10886.0, 410_000, 45_000, (11, 12, 1, 4), 248_000, 23_900
    ),
    ProvinceSpec(
        8,
        "นครราชสีมา",
        "Nakhon Ratchasima",
        "Northeast",
        2630058,
        20494.0,
        590_000,
        52_000,
        (11, 12, 1, 2),
        342_000,
        24_500,
    ),
    ProvinceSpec(
        9, "เชียงราย", "Chiang Rai", "North", 1299636, 11678.4, 330_000, 95_000, (11, 12, 1, 2), 132_000, 21_400
    ),
    ProvinceSpec(10, "สงขลา", "Songkhla", "South", 1432628, 7393.9, 370_000, 260_000, (2, 4, 9, 12), 268_000, 26_900),
    ProvinceSpec(
        11,
        "พระนครศรีอยุธยา",
        "Phra Nakhon Si Ayutthaya",
        "Central",
        820188,
        2556.6,
        480_000,
        145_000,
        (11, 12, 1, 4),
        435_000,
        29_300,
    ),
    ProvinceSpec(
        12,
        "ประจวบคีรีขันธ์",
        "Prachuap Khiri Khan",
        "West",
        552708,
        6367.6,
        510_000,
        110_000,
        (3, 4, 10, 11, 12),
        112_000,
        25_700,
    ),
)

YEARS: tuple[int, ...] = (2022, 2023, 2024, 2025)


def _seasonality_factor(month: int, peak_months: tuple[int, ...]) -> float:
    """Compute smooth seasonal multiplier with extra uplift in peak months."""
    wave = 1.0 + 0.14 * math.cos(2 * math.pi * (month - 12) / 12)
    return wave * (1.24 if month in peak_months else 0.92)


def build_database(db_path: Path = DEFAULT_DB_PATH, *, seed: int = 42, overwrite: bool = True) -> Path:
    """Create and populate the DuckDB analytical database at ``db_path``."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if overwrite and db_path.exists():
        db_path.unlink()

    rng = random.Random(seed)
    conn = duckdb.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE provinces (
                province_id INTEGER PRIMARY KEY,
                name_th VARCHAR NOT NULL,
                name_en VARCHAR NOT NULL,
                region VARCHAR NOT NULL,
                population INTEGER NOT NULL,
                area_km2 DOUBLE NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE tourism_monthly (
                province_id INTEGER NOT NULL REFERENCES provinces(province_id),
                year INTEGER NOT NULL,
                month INTEGER NOT NULL,
                domestic_visitors INTEGER NOT NULL,
                foreign_visitors INTEGER NOT NULL,
                hotel_occupancy_pct DOUBLE NOT NULL,
                tourism_revenue_m_thb DOUBLE NOT NULL,
                PRIMARY KEY (province_id, year, month)
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE economic_indicators (
                province_id INTEGER NOT NULL REFERENCES provinces(province_id),
                year INTEGER NOT NULL,
                gpp_m_thb DOUBLE NOT NULL,
                gpp_per_capita_thb DOUBLE NOT NULL,
                unemployment_pct DOUBLE NOT NULL,
                avg_monthly_income_thb INTEGER NOT NULL,
                PRIMARY KEY (province_id, year)
            );
            """
        )

        province_rows = [(p.province_id, p.name_th, p.name_en, p.region, p.population, p.area_km2) for p in PROVINCES]
        conn.executemany(
            "INSERT INTO provinces VALUES (?, ?, ?, ?, ?, ?)",
            province_rows,
        )

        # Post-2022 international tourism recovery trajectory
        foreign_recovery = {2022: 0.42, 2023: 0.78, 2024: 0.96, 2025: 1.05}
        domestic_growth = {2022: 0.88, 2023: 0.96, 2024: 1.02, 2025: 1.07}

        tourism_rows: list[tuple[int, int, int, int, int, float, float]] = []
        econ_rows: list[tuple[int, int, float, float, float, int]] = []

        for p in PROVINCES:
            for year in YEARS:
                y_idx = year - 2022
                gpp = round(p.gpp_m_thb * (1 + 0.032 * y_idx + rng.uniform(-0.01, 0.015)), 1)
                gpp_per_capita = round((gpp * 1_000_000) / p.population, 0)
                unemployment = round(max(0.5, 1.45 - 0.12 * y_idx + rng.uniform(-0.2, 0.25)), 2)
                income = int(round(p.avg_income_thb * (1 + 0.028 * y_idx + rng.uniform(-0.01, 0.01))))
                econ_rows.append((p.province_id, year, gpp, gpp_per_capita, unemployment, income))

                for month in range(1, 13):
                    season = _seasonality_factor(month, p.peak_months)
                    noise_d = rng.uniform(0.93, 1.07)
                    noise_f = rng.uniform(0.92, 1.08)
                    domestic = int(round(p.base_domestic * domestic_growth[year] * season * noise_d))
                    foreign = int(round(p.base_foreign * foreign_recovery[year] * season * noise_f))
                    occupancy = round(
                        min(
                            94.5,
                            max(
                                28.0,
                                44.0 + 26.0 * (season - 0.7) + 12.0 * foreign_recovery[year] + rng.uniform(-3.0, 3.0),
                            ),
                        ),
                        1,
                    )
                    # Foreign visitors typically spend ~3.2x domestic visitors per trip
                    revenue_m = round((domestic * 3_200 + foreign * 10_400) / 1_000_000, 2)
                    tourism_rows.append((p.province_id, year, month, domestic, foreign, occupancy, revenue_m))

        conn.executemany(
            "INSERT INTO tourism_monthly VALUES (?, ?, ?, ?, ?, ?, ?)",
            tourism_rows,
        )
        conn.executemany(
            "INSERT INTO economic_indicators VALUES (?, ?, ?, ?, ?, ?)",
            econ_rows,
        )
    finally:
        conn.close()

    return db_path


def ensure_database(db_path: Path = DEFAULT_DB_PATH) -> Path:
    """Build the database only if it does not exist yet."""
    if not db_path.exists():
        return build_database(db_path, overwrite=False)
    return db_path


def main() -> None:
    """CLI entrypoint to seed the DuckDB warehouse."""
    path = build_database(Settings.from_env().db_path)
    print(f"Seeded DuckDB warehouse at {path}")


if __name__ == "__main__":
    main()
