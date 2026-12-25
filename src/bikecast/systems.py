"""Bike-share systems we know about. Any GBFS system works: add its discovery URL.

Discovery URLs come from https://github.com/MobilityData/gbfs/blob/master/systems.csv
Trip-history buckets are public S3 buckets published by the operators.
"""

SYSTEMS = {
    "mobi": {
        "name": "Mobi Bike Share",
        "city": "Vancouver, BC",
        "tz": "America/Vancouver",
        "gbfs": "https://gbfs.kappa.fifteen.eu/gbfs/3.0/mobi/en/gbfs.json",
        "trips": None,  # monthly files on Google Drive, hour-rounded: see mobi_trips.py
    },
    "divvy": {
        "name": "Divvy",
        "city": "Chicago, IL",
        "tz": "America/Chicago",
        "gbfs": "https://gbfs.divvybikes.com/gbfs/2.3/gbfs.json",
        "trips": "https://divvy-tripdata.s3.amazonaws.com/{yyyymm}-divvy-tripdata.zip",
    },
    "citibike": {
        "name": "Citi Bike",
        "city": "New York, NY",
        "tz": "America/New_York",
        "gbfs": "https://gbfs.citibikenyc.com/gbfs/2.3/gbfs.json",
        "trips": "https://s3.amazonaws.com/tripdata/{yyyymm}-citibike-tripdata.zip",
    },
}
