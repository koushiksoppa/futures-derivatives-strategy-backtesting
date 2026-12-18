"""NSE order-book reconstruction.

* SYNTHETIC scenarios (hand-built order / trade messages) with exact expected
  books for every rule in ``fdsb.india.nse_book``, plus a seeded random
  stream checked against the reference ``fdsb.tick.book.L3Book``.
* GENUINE records: NSE's official F&O sample (skipped unless fetched with
  ``scripts/fetch_nse_samples.py``).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fdsb.events import ContractId, LabelError, Provenance, SourceFile, annotate, check_labels
from fdsb.events.raw import RawStore
from fdsb.events.store import EventStore
from fdsb.india.nse_book import reconstruct_book
from fdsb.tick.book import L3Book

CE = ContractId.option("NSE", "NFO", "NIFTY", "2026-12-29", 26000, "CE")
FUT = ContractId.future("NSE", "NFO", "NIFTY", "2026-12-29")
T0 = pd.Timestamp("2026-12-28 09:15", tz="Asia/Kolkata").value
FIX = Provenance("nse", "fao_hist_order_trade", "fixture", "order_level", "tests")
FIX_T = Provenance("nse", "fao_hist_order_trade", "fixture", "trade_tick", "tests")


def O(t, oid, side, action, price, size, c=CE, spread="*", market=False, stop=False):
    return {"ts_event": T0 + t, "instrument": c.key, "event_type": "MBO", "order_id": oid, "side": side,
            "action": action, "price": float(price), "size": float(size), "spread_type": spread,
            "is_market": market, "is_stop": stop, "_c": c}


def T(t, buy, sell, px, qty, c=CE, tid=None):
    return {"ts_event": T0 + t, "instrument": c.key, "event_type": "TRADE", "buy_order_id": buy,
            "sell_order_id": sell, "trade_px": float(px), "trade_sz": float(qty), "aggressor": 0,
            "trade_id": tid or (1000 + t), "_c": c}


def frames(orders, trades, prov_o=FIX, prov_t=FIX_T):
    def lab(rows, prov):
        if not rows:
            return pd.DataFrame(columns=["ts_event", "event_type"])
        df = pd.DataFrame(rows)
        cs = {r["_c"].key: r["_c"] for r in rows}
        df = df.drop(columns=["_c"]).assign(ts_recv=lambda d: d["ts_event"], sequence=np.arange(len(df)))
        return annotate(df, prov, cs)
    return lab(orders, prov_o), lab(trades, prov_t)


def run(orders, trades, mq="total", **kw):
    o, t = frames(orders, trades)
    return reconstruct_book(o, t, mq, **kw)


def last_quote(ev, c=CE):
    q = ev[(ev["event_type"] == "QUOTE") & (ev["contract_key"] == c.key)]
    return q.iloc[-1]


def levels(row, side, n=3):
    return [(row[f"{side}_px_{k:02d}"], row[f"{side}_sz_{k:02d}"], row[f"{side}_ct_{k:02d}"]) for k in range(n)
            if not np.isnan(row[f"{side}_px_{k:02d}"])]


# ===================================================================== rules
def test_book_build_and_aggressive_entry_with_fill_at_same_timestamp():
    orders = [O(1, 1, "B", "A", 100.0, 10), O(2, 2, "B", "A", 99.5, 5), O(3, 3, "B", "A", 100.0, 4),
              O(4, 4, "S", "A", 101.0, 8),
              O(10, 5, "S", "A", 100.0, 6)]                                  # marketable sell, same ts as trades
    trades = [T(10, 1, 5, 100.0, 6)]
    ev, rep, _ = run(orders, trades)
    q = last_quote(ev)
    assert levels(q, "bid") == [(100.0, 8.0, 2), (99.5, 5.0, 1)]           # order 1 partly filled (10 -> 4)
    assert levels(q, "ask") == [(101.0, 8.0, 1)]                            # order 5 fully filled, gone
    assert rep.crossed_snapshots == 0                                       # transient cross never emitted
    tr = ev[ev["event_type"] == "TRADE"].iloc[0]
    assert tr["aggressor"] == -1 and tr["aggressor_basis"] == "sell order message at trade time"
    assert rep.passive_checked == 1 and rep.passive_at_trade_price == 1
    assert (ev[ev["event_type"] == "QUOTE"]["ts_event"].diff().dropna() > 0).all()   # one snapshot per timestamp
    check_labels(ev)
    assert set(ev["granularity"]) == {"l1_tick"} and set(ev["data_class"]) == {"fixture"}


def test_ioc_remainder_cancel_and_market_orders_do_not_rest():
    orders = [O(1, 1, "S", "A", 100.0, 3),
              O(5, 2, "B", "A", 100.0, 5), O(5, 2, "B", "C", 100.0, 5),       # IOC: fills 3, rest cancelled
              O(6, 3, "B", "A", 0.0, 2, market=True)]
    ev, rep, _ = run(orders, [T(5, 2, 1, 100.0, 3)])
    q = last_quote(ev)
    assert levels(q, "bid") == [] and levels(q, "ask") == []
    assert rep.counts["market_entries_not_resting"] == 1


def test_modify_price_and_quantity_readings():
    orders = [O(1, 1, "S", "A", 101.0, 10), O(2, 9, "B", "A", 101.0, 4),
              O(5, 1, "S", "M", 102.0, 10)]
    trades = [T(2, 9, 1, 101.0, 4)]
    total = last_quote(run(orders, trades, "total")[0])
    remaining = last_quote(run(orders, trades, "remaining")[0])
    assert levels(total, "ask") == [(102.0, 6.0, 1)]                        # 10 total - 4 filled
    assert levels(remaining, "ask") == [(102.0, 10.0, 1)]                   # 10 open after the modify
    with pytest.raises(ValueError, match="modify_quantity"):
        run(orders, trades, "guess")


def test_stop_orders_rest_only_after_activation():
    orders = [O(1, 1, "B", "A", 99.0, 2, stop=True)]
    ev, rep, _ = run(orders, [])
    assert rep.counts["stop_entries_pending"] == 1 and (ev["event_type"] == "QUOTE").sum() == 0
    ev, rep, _ = run(orders + [O(3, 1, "B", "M", 99.0, 2, stop=False)], [])
    assert levels(last_quote(ev), "bid") == [(99.0, 2.0, 1)] and rep.counts["stop_activations"] == 1


def test_combination_orders_stay_out_of_the_outright_book():
    orders = [O(1, 1, "S", "A", 100.0, 5),
              O(2, 7, "B", "A", 1.5, 2, spread="2"), O(2, 7, "B", "A", 1.5, 2, c=FUT, spread="2")]
    ev, rep, _ = run(orders, [T(2, 7, 1, 100.0, 2)])
    assert levels(last_quote(ev), "ask") == [(100.0, 3.0, 1)]               # outright counterparty reduced
    assert rep.counts["combination_messages_skipped"] == 2
    assert rep.anomalies["fill_on_combination_order"] == 1
    assert (ev["contract_key"] == FUT.key).sum() == 0


def test_order_numbers_are_per_contract():
    orders = [O(1, 1, "B", "A", 100.0, 1), O(1, 1, "B", "A", 50.0, 2, c=FUT)]
    ev, rep, _ = run(orders, [])
    assert levels(last_quote(ev, CE), "bid") == [(100.0, 1.0, 1)]
    assert levels(last_quote(ev, FUT), "bid") == [(50.0, 2.0, 1)] and not rep.anomalies


def test_anomalies_are_counted_not_repaired():
    orders = [O(1, 1, "B", "A", 100.0, 5), O(2, 1, "B", "A", 100.0, 5),     # duplicate entry
              O(3, 8, "B", "C", 100.0, 1), O(4, 9, "S", "M", 100.0, 1),     # unknown order
              O(5, 2, "S", "A", 101.0, 2), O(20, 50, "B", "A", 90.0, 1)]   # last: order file continues
    trades = [T(6, 1, 2, 100.0, 2), T(7, 1, 2, 100.0, 1), T(8, 77, 2, 100.0, 1)]
    _, rep, _ = run(orders, trades)
    a = dict(rep.anomalies)
    assert a["duplicate_entry"] == 1 and a["cancel_unknown_order"] == 1 and a["modify_unknown_order"] == 1
    # sell order 2 (2 lots) receives 2 + 1 + 1: each fill beyond its size is counted
    assert a["fill_exceeds_order_quantity"] == 2 and a["fill_unknown_order"] == 1


def test_aggressor_unknown_when_both_or_neither_side_has_a_message():
    orders = [O(1, 1, "S", "A", 100.0, 5), O(1, 2, "B", "A", 99.0, 5),
              O(4, 2, "B", "M", 100.0, 5), O(4, 1, "S", "M", 100.0, 5), O(20, 50, "B", "A", 90.0, 1)]
    ev, rep, _ = run(orders, [T(4, 2, 1, 100.0, 1), T(9, 2, 1, 100.0, 1)])
    tr = ev[ev["event_type"] == "TRADE"]
    assert list(tr["aggressor"]) == [0, 0]
    assert list(tr["aggressor_basis"]) == ["both sides have a message at trade time", "no order message at trade time"]
    assert rep.summary()["aggressor_inferred_share"] == 0.0


def test_crossed_book_after_a_timestamp_is_flagged():
    ev, rep, _ = run([O(1, 1, "S", "A", 100.0, 1), O(2, 2, "B", "A", 101.0, 1)], [])
    assert rep.crossed_snapshots == 1 and bool(last_quote(ev)["book_crossed"])


def test_window_and_label_rules():
    orders, trades = [O(1, 1, "S", "A", 100.0, 1), O(2, 2, "B", "A", 100.0, 1)], [T(2, 2, 1, 100.0, 1),
                                                                                    T(50, 2, 1, 100.0, 1)]
    with pytest.raises(LabelError, match="extend beyond the last order"):
        run(orders, trades)
    _, rep, _ = run(orders, trades, window="common")
    assert rep.truncated == {"orders": 0, "trades": 1}
    # label mechanics only: parents labelled actual -> output reconstructed, with the parents' hashes
    act_o = Provenance("nse", "fao_hist_order_trade", "actual", "order_level", "tests",
                       source_files=[SourceFile("nse/x/o.DAT", "a" * 64, 1)])
    act_t = Provenance("nse", "fao_hist_order_trade", "actual", "trade_tick", "tests",
                       source_files=[SourceFile("nse/x/t.DAT", "b" * 64, 1)])
    o, t = frames(orders, trades[:1], act_o, act_t)
    ev, _, prov = reconstruct_book(o, t, "total", orders_provenance=act_o, trades_provenance=act_t)
    assert set(ev["data_class"]) == {"reconstructed"} and not ev["synthetic"].any()
    assert prov.derived_from == ("a" * 64, "b" * 64)
    o_fix, _ = frames(orders, [])
    with pytest.raises(LabelError, match="different data classes"):
        reconstruct_book(o_fix, t, "total")
    with pytest.raises(LabelError, match="only MBO"):
        reconstruct_book(t, t, "total")


def test_snapshots_match_the_reference_l3_book():
    """Seeded random stream (no fills): every snapshot equals L3Book.top / order_counts."""
    rng = np.random.default_rng(11)
    orders, live, oid = [], {}, 0
    for t in range(1, 400):
        if live and rng.random() < 0.35:
            k = int(rng.choice(list(live)))
            if rng.random() < 0.5:
                orders.append(O(t, k, live[k], "C", 0.0, 1))
                del live[k]
            else:
                orders.append(O(t, k, live[k], "M", 100 + rng.integers(-5, 6) * 0.05, int(rng.integers(1, 9))))
        else:
            oid += 1
            side = "B" if rng.random() < 0.5 else "S"
            base = 99.0 if side == "B" else 101.0
            live[oid] = side
            orders.append(O(t, oid, side, "A", base + rng.integers(-5, 6) * 0.05, int(rng.integers(1, 9))))
    ev, rep, _ = run(orders, [])
    ref, snaps = L3Book(), []
    for r in orders:
        ref.apply({"A": "A", "M": "M", "C": "C"}[r["action"]], r["order_id"], {"B": "B", "S": "A"}[r["side"]],
                  r["price"], r["size"])
        bids, asks = ref.top(5)
        snaps.append((bids, asks, ref.order_counts("B", [b[0] for b in bids]),
                      ref.order_counts("A", [a[0] for a in asks])))
    q = ev[ev["event_type"] == "QUOTE"].reset_index(drop=True)
    assert len(q) == len(orders) and not rep.anomalies
    for i, (bids, asks, bc, ac) in enumerate(snaps):
        for k in range(5):
            for side, lv, ct in (("bid", bids, bc), ("ask", asks, ac)):
                px, sz = lv[k]
                if np.isnan(px):
                    assert np.isnan(q.loc[i, f"{side}_px_{k:02d}"])
                else:
                    assert (q.loc[i, f"{side}_px_{k:02d}"], q.loc[i, f"{side}_sz_{k:02d}"],
                            q.loc[i, f"{side}_ct_{k:02d}"]) == (px, sz, ct[k])


# ===================================================================== genuine NSE sample
SAMPLE = Path(__file__).parent / "fixtures" / "nse" / "FAO"
genuine = pytest.mark.skipif(not (SAMPLE / "FAO_Orders_DDMMYYYY_XX.txt").exists(),
                             reason="NSE sample not fetched (scripts/fetch_nse_samples.py)")


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    from fdsb.india.nse_hist import ingest_nse_file
    store = RawStore(tmp_path_factory.mktemp("raw"))
    o = ingest_nse_file(SAMPLE / "FAO_Orders_DDMMYYYY_XX.txt", data_class="fixture", raw_store=store,
                        trade_date="2024-04-10", file_kind="orders", variant="full")[0]
    t = ingest_nse_file(SAMPLE / "FAO_Trades_DDMMYYYY_XX.txt", data_class="fixture", raw_store=store,
                        trade_date="2024-04-10", file_kind="trades", variant="full")[0]
    return o, t


@genuine
@pytest.mark.parametrize("mq, quantity_anomalies, snapshots", [
    ("total", {"modify_to_no_remaining_quantity": 3, "fill_exceeds_order_quantity": 2}, 231_799),
    ("remaining", {}, 231_800),
])
def test_genuine_sample_reconstruction(sample, tmp_path, mq, quantity_anomalies, snapshots):
    o, t = sample
    with pytest.raises(LabelError, match="extend beyond"):
        reconstruct_book(o.events, t.events, mq)                     # the sample files cover different spans
    ev, rep, prov = reconstruct_book(o.events, t.events, mq, window="common",
                                     orders_provenance=o.provenance, trades_provenance=t.provenance)
    s = rep.summary()
    assert (s["order_messages"], s["trades"], s["snapshots"]) == (300_000, 1_499, snapshots)
    assert s["crossed_snapshots"] == 0 and s["passive_at_trade_price_share"] == 1.0
    assert s["aggressor"] == {"sell": 857, "buy": 625, "ambiguous": 17}
    assert s["anomalies"] == {"duplicate_entry": 53, "cancel_unknown_order": 30, "fill_on_combination_order": 99,
                              **quantity_anomalies}
    assert s["counts"]["combination_messages_skipped"] == 23_961
    assert set(prov.derived_from) == {o.provenance.source_files[0].sha256, t.provenance.source_files[0].sha256}
    check_labels(ev)
    if mq == "remaining":
        store = EventStore(tmp_path)
        store.write(ev, prov)
        back = store.read("fixture", "NSE", "fao_book_reconstructed")
        assert len(back) == len(ev) and back["ts_event"].is_monotonic_increasing
