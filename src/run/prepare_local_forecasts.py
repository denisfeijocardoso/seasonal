"""Preparacao independente de BAM e ECHAM antes do realtime."""
import argparse
from src.data.prepare_echam_bam_forecast import prepare_bam_forecast, prepare_echam_forecast
from src.run.common import select_variables, validate_month


def prepare_local_forecasts(year, month, variables, models):
    validate_month(month)
    if 'bam' in models:
        prepare_bam_forecast(year, month, variables)
    if 'echam' in models:
        prepare_echam_forecast(year, month, variables)


def main():
    import logging
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--year', type=int, required=True)
    parser.add_argument('--month', type=int, required=True)
    parser.add_argument('--model', choices=('all', 'bam', 'echam'), default='all')
    parser.add_argument('--var', choices=('prec', 't2mt'))
    args = parser.parse_args()
    models = ['bam', 'echam'] if args.model == 'all' else [args.model]
    prepare_local_forecasts(args.year, args.month, select_variables(args.var), models)


if __name__ == '__main__':
    main()
