"""Optuna-Storage, das einen Neustart der PostgreSQL ueberlebt.

HINTERGRUND, 2026-08-30
-----------------------
Auf w-lambdablade2 laeuft jeden Sonntag um 03:01 ein `apt upgrade -y`
(root-crontab; nachweisbar in /var/log/apt/history.log am 02., 09., 16., 23.
und 30. August). Am 2026-08-30 wurden dabei libssl3t64, libpam-modules und
procps erneuert; needrestart hat daraufhin die PostgreSQL neu gestartet
(`pg_postmaster_start_time()` = 03:03:04).

Folge: ALLE 26 Wind-Worker auf L2, L1 und WS sind zwischen 03:02 und 03:37
gestorben - jeder genau einmal, sobald er das naechste Mal ans Storage ging:

    psycopg2.OperationalError: server closed the connection unexpectedly
    optuna.exceptions.StorageInternalError: An exception is raised during
    the commit.

Das war kein Einzeltrial-Schaden. 25 Trials wurden auf FAIL gesetzt, und die
HPO stand danach 30 Stunden still, weil der Fehler den PROZESS beendet hat:
`study.optimize(catch=(RuntimeError, ValueError))` faengt nur, was IN der
Zielfunktion fliegt. StorageInternalError entsteht in Optunas eigener
`_tell`-Phase, also ausserhalb von `catch`.

ZWEI SCHICHTEN, beide noetig
----------------------------
1. `pool_pre_ping=True`. SQLAlchemy setzt vor jeder Ausleihe aus dem Pool ein
   billiges SELECT 1 ab und baut die Verbindung neu auf, wenn sie tot ist.
   Das faengt den Normalfall: Verbindung war ueber den Neustart hinweg im
   Pool geparkt. `pool_recycle` wirft Verbindungen zusaetzlich nach einer
   Viertelstunde weg, damit gar nicht erst welche ueber einen Neustart
   hinweg leben.
2. Ein Wiederholungsring um `study.optimize`. Reisst die Verbindung MITTEN
   im Commit, hilft kein pre-ping - der Fehler ist dann schon passiert. Der
   Ring wartet kurz und macht weiter; der angefangene Trial bleibt FAIL, der
   Worker lebt. Ohne ihn kostet ein Datenbankhickser den ganzen Lauf.
"""
from __future__ import annotations

import time

import optuna
from optuna.exceptions import StorageInternalError


def robustes_storage(url: str, pool_recycle: int = 900):
    """Storage aus einer URL, das einen DB-Neustart uebersteht.

    sqlite bekommt kein Pooling-Argument - dort gibt es keine Verbindung, die
    ueber das Netz sterben koennte, und SQLAlchemy nimmt fuer file-basierte
    sqlite ohnehin einen anderen Pool.
    """
    if url.startswith("sqlite"):
        return url
    return optuna.storages.RDBStorage(
        url=url,
        engine_kwargs={"pool_pre_ping": True, "pool_recycle": pool_recycle},
        # Optuna wiederholt Deadlocks/Serialisierungsfehler selbst; die Zahl
        # gilt fuer den einzelnen Aufruf, nicht fuer den ganzen Trial.
        heartbeat_interval=None,
    )


def _ist_fremdzustand(e: BaseException) -> bool:
    """True fuer 'Cannot tell a FAIL/COMPLETE/PRUNED trial.'

    Optunas `catch` deckt das nicht ab: der Fehler entsteht in _tell, also
    NACH der Zielfunktion. Er tritt auf, wenn jemand von aussen den Zustand
    des laufenden Trials gesetzt hat - etwa bei einem Aufraeumlauf, der
    Zombies auf FAIL setzt und dabei einen noch lebenden Trial erwischt.
    Genau das ist am 2026-08-31 passiert und hat drei L2-Worker gekostet:
    der Trial war verloren, der Worker musste es nicht sein.
    """
    return isinstance(e, ValueError) and "Cannot tell a" in str(e)


def optimize_robust(study, objective, *, n_trials, callbacks, catch,
                    versuche: int = 20, pause: float = 30.0, **kwargs):
    """`study.optimize` mit Wiederholung nach Aussetzern AUSSERHALB von `catch`.

    Bricht ab, sobald `optimize` normal zurueckkehrt (Ziel erreicht oder
    n_trials erschoepft). Beide gefangenen Faelle kosten den laufenden Trial,
    nicht den Worker.
    """
    for versuch in range(1, versuche + 1):
        try:
            study.optimize(objective, n_trials=n_trials,
                           callbacks=callbacks, catch=catch, **kwargs)
            return
        except StorageInternalError as e:
            if versuch == versuche:
                raise
            print(f"  Storage-Aussetzer ({versuch}/{versuche}): {e}\n"
                  f"  warte {pause:.0f} s und mache weiter.", flush=True)
            time.sleep(pause)
        except ValueError as e:
            if not _ist_fremdzustand(e) or versuch == versuche:
                raise
            print(f"  Trial von aussen abgeschlossen ({versuch}/{versuche}): "
                  f"{e}\n  mache mit dem naechsten weiter.", flush=True)
