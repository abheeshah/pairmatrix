"""Tests for the interactive pairs pathway."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from pairsmodel import pathway


def test_report_pep_ko_calls_report_pair():
    with patch.object(pathway, "report_pair", return_value=MagicMock()) as mock_rp:
        pathway.report_pep_ko()
    mock_rp.assert_called_once_with("PEP", "KO", label="Pepsi vs Coke")


def test_report_xom_cvx_calls_report_pair():
    with patch.object(pathway, "report_pair", return_value=MagicMock()) as mock_rp:
        pathway.report_xom_cvx()
    mock_rp.assert_called_once_with("XOM", "CVX", label="Exxon vs Chevron")


def test_report_gs_ms_calls_report_pair():
    with patch.object(pathway, "report_pair", return_value=MagicMock()) as mock_rp:
        pathway.report_gs_ms()
    mock_rp.assert_called_once_with("GS", "MS", label="Goldman vs Morgan Stanley")


def test_report_wmt_tgt_calls_report_pair():
    with patch.object(pathway, "report_pair", return_value=MagicMock()) as mock_rp:
        pathway.report_wmt_tgt()
    mock_rp.assert_called_once_with("WMT", "TGT", label="Walmart vs Target")


def test_report_v_ma_calls_report_pair():
    with patch.object(pathway, "report_pair", return_value=MagicMock()) as mock_rp:
        pathway.report_v_ma()
    mock_rp.assert_called_once_with("V", "MA", label="Visa vs Mastercard")


def test_report_pair_builds_config_and_runs_engine():
    fake_result = MagicMock()
    with patch.object(pathway, "PairsTradingEngine") as mock_engine_cls:
        mock_engine_cls.return_value.run.return_value = fake_result
        result = pathway.report_pair("pep", "ko", label="Pepsi vs Coke")

    assert result is fake_result
    cfg = mock_engine_cls.call_args.args[0]
    assert cfg.ticker_a == "PEP"
    assert cfg.ticker_b == "KO"
    assert cfg.output_png.name == "pairs_trading_PEP_KO.png"
    assert cfg.output_report.name == "pairs_trading_report_PEP_KO.md"
    mock_engine_cls.return_value.run.assert_called_once_with()


def test_report_custom_uppercases_and_runs():
    inputs = iter(["aapl", "msft"])
    report_fn = MagicMock(return_value=MagicMock())

    pathway.report_custom(input_fn=lambda _p: next(inputs), report_fn=report_fn)

    report_fn.assert_called_once_with("AAPL", "MSFT")


def test_report_custom_rejects_empty_ticker():
    inputs = iter(["", "MSFT"])
    report_fn = MagicMock()

    result = pathway.report_custom(
        input_fn=lambda _p: next(inputs), report_fn=report_fn
    )

    assert result is None
    report_fn.assert_not_called()


def test_report_custom_rejects_identical_tickers():
    inputs = iter(["PEP", "pep"])
    report_fn = MagicMock()

    result = pathway.report_custom(
        input_fn=lambda _p: next(inputs), report_fn=report_fn
    )

    assert result is None
    report_fn.assert_not_called()


def test_main_menu_choice_1_hits_pep_ko():
    pep = MagicMock()
    inputs = iter(["1", "0"])

    code = pathway.main_menu(
        input_fn=lambda _p: next(inputs),
        handlers={"1": pep},
    )

    assert code == 0
    pep.assert_called_once_with()


def test_main_menu_choice_6_hits_custom():
    custom = MagicMock(return_value=None)
    inputs = iter(["6", "0"])

    code = pathway.main_menu(
        input_fn=lambda _p: next(inputs),
        handlers={},
        custom_fn=custom,
    )

    assert code == 0
    custom.assert_called_once()


def test_main_menu_quit_without_handlers():
    inputs = iter(["0"])
    pep = MagicMock()

    code = pathway.main_menu(
        input_fn=lambda _p: next(inputs),
        handlers={"1": pep},
    )

    assert code == 0
    pep.assert_not_called()


def test_report_pair_rejects_same_ticker():
    with pytest.raises(ValueError, match="different"):
        pathway.report_pair("PEP", "PEP")
