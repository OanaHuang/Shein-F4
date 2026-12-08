"""Validate installed dependencies; the only fit is a 100-row synthetic smoke."""

import os

from monitor_environment import save, verify


def main():
    report = {
        'phase': 'verifying',
        'check_scope': 'imports, pip check, 100 synthetic rows / 5 NGBoost rounds / 1 thread',
        'formal_training_started': False,
        'worker_pid': os.getpid(),
    }
    verify(report)
    report['phase'] = 'finished'
    save(report)
    print(report['status'])
    return 0 if report['status'] == 'ready' else 1


if __name__ == '__main__':
    raise SystemExit(main())
