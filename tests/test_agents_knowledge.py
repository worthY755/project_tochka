"""Selector interface and durable append-only knowledge records, without retrieval."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from agents_fixture import export_to
from nir_eval.agents.knowledge import EmptyKnowledgeBase,JsonlKnowledgeStore,validate_entry,validate_search_result
from nir_eval.agents.common import copy_json
from nir_eval.business.schema import ValidationError,load_jsonl


class KnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        export=export_to(self.root/'export')
        self.entry={'schema_version':'knowledge-entry-v1','card_sha256':export.card_ref()['card_sha256'],
            'process_name':export.card['process']['name'],'case_ids':[export.case['id']],
            'similarity_key':export.similarity_key(),'policy':export.policy,'winner':None,'per_config_stats':None,'coverage':None,
            'provenance':{'selection_sha256':'a'*64,'sources':[],'validation_only':True},'recorded_at_utc':'2026-12-15T00:00:00+00:00'}

    def test_empty_base_is_always_explicit_miss(self):
        self.assertEqual(EmptyKnowledgeBase().search({'anything':'data'}),{'reason':'empty_base'})

    def test_record_appends_fsyncs_and_never_rewrites_previous_rows(self):
        path=self.root/'knowledge.jsonl';store=JsonlKnowledgeStore(path)
        with patch('nir_eval.agents.common.os.fsync',wraps=__import__('os').fsync) as sync:
            store.record(self.entry);before=path.read_bytes()
            second=copy_json(self.entry);second['provenance']['selection_sha256']='b'*64
            store.record(second)
        self.assertTrue(path.read_bytes().startswith(before));self.assertEqual(len(load_jsonl(path)),2)
        self.assertEqual(sync.call_count,2)

    def test_bad_entry_or_missing_selection_cannot_be_written(self):
        for change in [lambda e:e['provenance'].pop('selection_sha256'),lambda e:e.update(schema_version='future'),
                       lambda e:e.update(card_sha256='not-a-hash'),lambda e:e.update(coverage=-1),
                       lambda e:e.update(winner={'model':'invented'}),lambda e:e.update(recorded_at_utc='2026-12-15')]:
            entry=copy_json(self.entry);change(entry)
            with self.subTest(change=change),self.assertRaises(ValidationError):JsonlKnowledgeStore(self.root/'never.jsonl').record(entry)
        self.assertFalse((self.root/'never.jsonl').exists())

    def test_miss_cannot_smuggle_hit_and_hit_needs_evidence_fields(self):
        for result in [{'reason':'empty','experiment':'hidden'},{'experiment':'x'},
                       {'experiment':'x','entry_sha256':'a'*64,'coverage':False,'freshness':None}]:
            with self.subTest(result=result),self.assertRaises(ValidationError):validate_search_result(result)
        hit={'experiment':'measured-source','entry_sha256':'a'*64,'coverage':None,'freshness':None}
        self.assertEqual(validate_search_result(hit),hit)


if __name__=='__main__':unittest.main()
