PART = (
    "CASE WHEN count(*) OVER (PARTITION BY l.joined) > 1 THEN CAST(row_number() OVER (PARTITION BY l.joined ORDER"
    " BY l.shift, l.stay) AS INTEGER) END AS part"
)


def without_copies(relation, columns, at, stay="stay"):
    return f"""
        SELECT {columns}
        FROM {relation}
        WHERE part IS NULL OR row_id IS NULL
        UNION ALL
        SELECT {columns}
        FROM {relation}
        WHERE part IS NOT NULL AND row_id IS NOT NULL
        QUALIFY part = min(part) OVER (
            PARTITION BY {stay}, concept, source, row_id ORDER BY {at}
            RANGE BETWEEN 0.02 PRECEDING AND 0.02 FOLLOWING
        )
    """
