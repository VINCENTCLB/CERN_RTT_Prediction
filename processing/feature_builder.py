from pathlib import Path

from processing.flow_data import FlowData
from processing.ip_addresses import IpPrefixes


class FeatureBuilder:
    def __init__(self, root):
        self.root = root
        self.data = FlowData(root)

    def build(self, output=None, eligible_only=False):

        # prefixes once per address instead of once per flow
        addresses = self.data.query("""
            SELECT DISTINCT ip FROM (
                SELECT "meta.src_ip" AS ip FROM flows
                UNION
                SELECT "meta.dst_ip" FROM flows
            ) WHERE ip IS NOT NULL
        """)["ip"].tolist()
        lookup = IpPrefixes().table(addresses)

        # DuckDB can join this table without saving another file
        self.data.con.register("ip_lookup", lookup)

        if output is None:
            output = self.root / "data" / "features.parquet"
        output.parent.mkdir(parents=True, exist_ok=True)
        split = self.data.split_label()
        filter_sql = ""
        if eligible_only:
            train_end = self.data.splits["train_end_inclusive"]
            val_end = self.data.splits["validation_end_inclusive"]
            filter_sql = f"""
                WHERE end_rtt <> 0 AND isfinite(end_rtt) AND isfinite(delta_rtt)
                  AND try_cast(flow_end AS TIMESTAMPTZ) >= try_cast(flow_start AS TIMESTAMPTZ)
                  AND (
                    ({split}) = 'test'
                    OR (({split}) = 'train' AND cast(flow_end AS TIMESTAMPTZ) <= TIMESTAMPTZ '{train_end}')
                    OR (({split}) = 'validation' AND cast(flow_end AS TIMESTAMPTZ) <= TIMESTAMPTZ '{val_end}')
                  )
            """
        
        # keep target laval but exclude the end of event label
        self.data.con.execute(f"""
            COPY (
                SELECT
                    delta_rtt,
                    start_rtt,
                    {split} AS split,
                    date_part('hour', cast(flow_start AS TIMESTAMPTZ)) AS hour_utc,
                    date_part('dow', cast(flow_start AS TIMESTAMPTZ)) AS day_of_week_utc,
                    src.broad AS src_broad,
                    src.medium AS src_medium,
                    src.narrow AS src_narrow,
                    dst.broad AS dst_broad,
                    dst.medium AS dst_medium,
                    dst.narrow AS dst_narrow,
                    "meta.src_port",
                    "meta.dst_port",
                    "meta.cric.src.name",
                    "meta.cric.dst.name",
                    "meta.cric.src.asn",
                    "meta.cric.dst.asn",
                    "meta.application",
                    "meta.experiment_name",
                    "meta.activity_id",
                    "meta.ip_version",
                    "meta.syslog.hostname"
                FROM flows AS flow
                LEFT JOIN ip_lookup AS src ON src.ip = flow."meta.src_ip"
                LEFT JOIN ip_lookup AS dst ON dst.ip = flow."meta.dst_ip"
                {filter_sql}
            ) TO '{output.as_posix()}' (FORMAT PARQUET)
        """)
        print("saved", output)


if __name__ == "__main__":
    FeatureBuilder(Path.cwd()).build()
