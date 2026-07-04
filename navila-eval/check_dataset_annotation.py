import json

data_path="/mnt/sdc/weiguanzhao/NaVILA-Dataset/R2R/annotations.json"
# data_path="/mnt/sdc/weiguanzhao/NaVILA-Dataset/RxR/annotations.json"

with open(data_path) as fp:
    list_data_dict = json.load(fp)

    """
    [
        { 
            "video_id" = str,
            "q" = str,
            "a" = str,
            "frames" = [str,],
        },
        ...
    ]
    """