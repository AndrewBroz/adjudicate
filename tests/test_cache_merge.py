import json
import multiprocessing

from adjudicate.core import Cache, Decision
from test_adjudicate import item


def _add_and_save(path, key, barrier):
    cache = Cache(path)
    cache.data[key] = {"choice": "KEEP"}
    barrier.wait()
    cache.save()


def test_concurrent_saves_keep_both_entries(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    path = tmp_path / "cache.json"
    for n in range(20):
        barrier = ctx.Barrier(2)
        procs = [ctx.Process(target=_add_and_save, args=(path, f"{n}-{who}", barrier))
                 for who in "ab"]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
            assert p.exitcode == 0
        assert {f"{n}-a", f"{n}-b"} <= set(json.loads(path.read_text()))


def test_model_entry_does_not_replace_user_entry_on_disk(tmp_path):
    path = tmp_path / "cache.json"
    mine = Cache(path)
    mine.put("k", Decision(item(), "license", 0.9, "model"))
    other = Cache(path)
    other.put_user("k", "licence")
    other.save()
    mine.save()
    assert json.loads(path.read_text())["k"]["decided_by"] == "user"
    assert mine.data["k"]["choice"] == "licence"


def test_save_refreshes_data_with_other_writers_entries(tmp_path):
    path = tmp_path / "cache.json"
    mine = Cache(path)
    other = Cache(path)
    other.data["theirs"] = {"choice": "KEEP"}
    other.save()
    mine.data["mine"] = {"choice": "KEEP"}
    mine.save()
    assert set(mine.data) == {"theirs", "mine"}


def test_invalid_json_on_disk_counts_as_empty(tmp_path):
    path = tmp_path / "cache.json"
    path.write_text("{oops")
    cache = Cache(path)
    cache.data["k"] = {"choice": "KEEP"}
    cache.save()
    assert json.loads(path.read_text()) == {"k": {"choice": "KEEP"}}


def test_unchanged_entries_do_not_overwrite_newer_ones_on_disk(tmp_path):
    path = tmp_path / "cache.json"
    seed = Cache(path)
    seed.put_user("k", "A")
    seed.save()
    first, second = Cache(path), Cache(path)
    second.put_user("k", "B")
    second.save()
    first.data["other"] = {"choice": "KEEP"}
    first.save()
    on_disk = json.loads(path.read_text())
    assert on_disk["k"]["choice"] == "B" and "other" in on_disk
    assert first.data == on_disk


def test_non_object_json_on_disk_counts_as_empty(tmp_path):
    path = tmp_path / "cache.json"
    path.write_text("[1, 2]")
    cache = Cache(path)
    assert cache.data == {}
    cache.data["k"] = {"choice": "KEEP"}
    cache.save()
    assert json.loads(path.read_text()) == {"k": {"choice": "KEEP"}}


def test_a_deleted_entry_is_deleted_on_disk(tmp_path):
    path = tmp_path / "cache.json"
    path.write_text(json.dumps({"gone": {"choice": "a"}, "stays": {"choice": "b"}}))
    cache = Cache(path)
    del cache.data["gone"]
    other = Cache(path)                       # another process adds an entry meanwhile
    other.data["new"] = {"choice": "c"}
    other.save()
    cache.save()
    assert set(json.loads(path.read_text())) == {"stays", "new"}
    assert set(cache.data) == {"stays", "new"}


def test_an_entry_changed_on_disk_since_it_was_read_is_not_deleted(tmp_path):
    path = tmp_path / "cache.json"
    path.write_text(json.dumps({"k": {"choice": "a"}}))
    cache = Cache(path)
    del cache.data["k"]
    other = Cache(path)
    other.data["k"] = {"choice": "b", "decided_by": "user"}
    other.save()
    cache.save()
    assert json.loads(path.read_text())["k"]["choice"] == "b"
