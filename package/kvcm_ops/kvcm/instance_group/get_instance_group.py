import argparse
from ..common.cache_sizing import format_cache_sizing
from ..common.common_args import create_common_parser
from ..common.http_helper import http_post
from ...util.json_helper import pretty_print_json

'''
curl -g -vvv -X POST http://localhost:56040/api/getInstanceGroup \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{
    "trace_id": "default_trace_id",
    "name": "default"
}'
'''

def parse_args():
    common_parser = create_common_parser()
    parser = argparse.ArgumentParser(
        prog="python3 script.kvcm.instance_group.get_instance_group",
        description="kvcm: get_instance_group.",
        parents=[common_parser],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "--name",
        "-n",
        type=str,
        required=True,
        help="group name"
    )

    args = parser.parse_args()
    return args


def main():
    args = parse_args()
    data = {
        "trace_id": args.trace_id,
        "name": args.name
    }
    result = http_post(args.host, "/api/getInstanceGroup", data, args.verbose)
    pretty_print_json(format_cache_sizing(result))

if __name__ == "__main__":
    main()