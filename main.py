from __future__ import annotations

import re
from pathlib import Path

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType

from spark_setup import get_spark

DATA_PATH = Path(__file__).resolve().parent / "avtovaz.csv"

COLUMN_RENAMES = {
    "Год": "год",
    "Реализация (внутренний рынок: тыс)": "реализация_внутренний_рынок_тыс",
    "Реализация (внешний рынок: тыс)": "реализация_внешний_рынок_тыс",
    "Себестоимость реализации (млн. руб)": "себестоимость_реализации_млн_руб",
    "Валовая прибыль от реализации": "валовая_прибыль_от_реализации",
    "Общая сумма дивидендов (млн. руб)": "общая_сумма_дивидендов_млн_руб",
    "Чистая прибыль отчётного года(млн. руб)": "чистая_прибыль_отчётного_года_млн_руб",
    "Всего текущие активы": "всего_текущие_активы",
    "Потоки денежных средств от инвестиционной деятельности": "потоки_дс_инвестиционной_деятельности",
    "Потоки денежных средств от фин деятельности": "потоки_дс_фин_деятельности",
    "Чистые денежные средства  от операционной деятельности": "чистые_дс_операционной_деятельности",
    " Прибыль до налогов": "прибыль_до_налогов",
    " Тип": "тип",
}

DOUBLE_COLUMNS = [
    "реализация_внутренний_рынок_тыс",
    "реализация_внешний_рынок_тыс",
    "себестоимость_реализации_млн_руб",
    "валовая_прибыль_от_реализации",
    "общая_сумма_дивидендов_млн_руб",
    "чистая_прибыль_отчётного_года_млн_руб",
    "всего_текущие_активы",
    "потоки_дс_инвестиционной_деятельности",
    "потоки_дс_фин_деятельности",
    "чистые_дс_операционной_деятельности",
    "прибыль_до_налогов",
]


def to_snake_case(name: str) -> str:
    name = name.strip().lower()
    name = re.sub(r"[^\wа-яё]+", "_", name, flags=re.IGNORECASE)
    name = re.sub(r"_+", "_", name).strip("_")
    return name


def prepare_data(spark) -> DataFrame:
    df = spark.read.option("header", True).option("encoding", "UTF-8").csv(str(DATA_PATH))

    rename_map = {}
    for col in df.columns:
        if col in COLUMN_RENAMES:
            rename_map[col] = COLUMN_RENAMES[col]
        else:
            rename_map[col] = to_snake_case(col)

    for old, new in rename_map.items():
        df = df.withColumnRenamed(old, new)

    df = df.withColumn("год", F.col("год").cast(IntegerType()))
    for col_name in DOUBLE_COLUMNS:
        if col_name in df.columns:
            df = df.withColumn(col_name, F.col(col_name).cast(DoubleType()))

    return df


def task1_profit_dynamics(df: DataFrame) -> DataFrame:
    w_year = Window.orderBy("год")
    profit = F.col("чистая_прибыль_отчётного_года_млн_руб")

    result = (
        df.select(
            F.col("год"),
            profit.alias("чистая_прибыль_отчётного_года_млн_руб"),
            F.lag(profit).over(w_year).alias("чистая_прибыль_предыдущего_года"),
        )
        .withColumn(
            "изменение_прибыли",
            F.col("чистая_прибыль_отчётного_года_млн_руб")
            - F.col("чистая_прибыль_предыдущего_года"),
        )
        .withColumn(
            "ранг_роста_прибыли",
            F.rank().over(
                Window.orderBy(F.col("изменение_прибыли").desc_nulls_last())
            ),
        )
        .orderBy("ранг_роста_прибыли")
    )
    return result


def task2_profit_categories(df: DataFrame) -> DataFrame:
    profit = F.col("чистая_прибыль_отчётного_года_млн_руб")
    total_sales = (
        F.col("реализация_внутренний_рынок_тыс") + F.col("реализация_внешний_рынок_тыс")
    )

    categorized = df.withColumn(
        "категория_прибыли",
        F.when(profit > 5000, "Высокоприбыльный год")
        .when((profit >= 1000) & (profit <= 5000), "Среднеприбыльный год")
        .when((profit > 0) & (profit < 1000), "Низкоприбыльный год")
        .when(profit < 0, "Убыточный год")
        .when(profit == 0, "Нулевая прибыль"),
    ).withColumn("общая_реализация_тыс_шт", total_sales)

    result = (
        categorized.groupBy("категория_прибыли")
        .agg(
            F.count("*").alias("количество_лет"),
            F.round(F.avg("общая_реализация_тыс_шт"), 2).alias(
                "средняя_общая_реализация_тыс_шт"
            ),
        )
        .orderBy(F.col("количество_лет").desc())
    )
    return result


def main() -> None:
    spark = get_spark("avtovaz-analysis")
    df = prepare_data(spark)

    print("Подготовленные данные:")
    df.printSchema()
    df.show(5, truncate=False)

    print("Задание 1: динамика чистой прибыли и ранжирование")
    task1_profit_dynamics(df).show(truncate=False)

    print("Задание 2: категории прибыли и агрегация")
    task2_profit_categories(df).show(truncate=False)

    spark.stop()


if __name__ == "__main__":
    main()
