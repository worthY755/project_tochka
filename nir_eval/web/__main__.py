import argparse
from .server import main

if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Tochka: локальный веб-демо-просмотрщик (127.0.0.1)')
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--runs', default=None, help='Папка прогонов (по умолчанию <проект>/runs)')
    p.add_argument('--cards', action='append', default=[], help='Дополнительная папка с экспортами карточек (можно несколько)')
    args = p.parse_args()
    raise SystemExit(main(port=args.port, runs_dir=args.runs, card_dirs=args.cards))
