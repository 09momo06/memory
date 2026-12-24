import unittest
from improvements.dmem_followup_20261206.sidecar import extract,serialize,deserialize,select,repair

class SidecarTests(unittest.TestCase):
    def test_opaque_case_zeros_and_dictionary_roundtrip(self):
        root=bytes(32768);text='Narrator: The code for AldenA is A0001Qb.'
        fs,_=extract(text);rs=[dict(f,slot=0) for f in fs];b,selected,dropped=select(root,rs,1024,True)
        read,stat=deserialize(root,b);self.assertEqual(len(read),len(selected));self.assertEqual(stat['total_bytes'],sum(stat[k] for k in ['header_bytes','dictionary_bytes','record_bytes','padding_bytes']))
        hs,a,_=repair(root,b,['Narrator: The code for AldenA is A1QB.']);self.assertIn('A0001Qb',hs[0]);self.assertEqual(len(b)%8,0)
        with self.assertRaises(AssertionError):deserialize(b'x'+root[1:],b)
    def test_roles_vs_same_fields_under_date_reordering(self):
        root=bytes(32768);text='Narrator: AldenA moved the visit from June 12 to July 18.';hyp='Narrator: AldenA rescheduled the visit to August 19 from May 11.'
        fs,_=extract(text);rs=[dict(f,slot=0) for f in fs if f['kind']=='date']
        roles,_,_=repair(root,serialize(root,rs,True),[hyp]);values,_,_=repair(root,serialize(root,rs,False),[hyp])
        self.assertIn('to July 18 from June 12',roles[0]);self.assertIn('to June 12 from July 18',values[0])
    def test_multi_value_units_hard_cap_and_no_anchor(self):
        root=bytes(32768);text='Narrator: AldenA paid BrinaB 005 dollars and CevinC paid DoriaD 005 euros.'
        fs,info=extract(text);self.assertFalse(info['parsed']);self.assertEqual([f['value'] for f in fs if f['kind']=='num'],['005','005']);self.assertEqual(len([f for f in fs if f['kind']=='unit']),2)
        rs=[dict(f,slot=0) for f in fs];b,selected,dropped=select(root,rs,48,True);self.assertLessEqual(len(b),48);self.assertGreater(len(dropped),0)
        hs,a,_=repair(root,b,['Narrator: No relevant output.']);self.assertEqual(hs,['Narrator: No relevant output.']);self.assertTrue(all(x['state']=='NO_MATCH_KEEP_ORIGINAL' for x in a[0]['bindings']))
    def test_empty_payload_has_real_cost(self):
        b=serialize(bytes(32768),[],False);self.assertEqual(len(b),24);self.assertEqual(deserialize(bytes(32768),b)[0],[])
    def test_prefix_currency_alias_never_produces_dollars95(self):
        root=bytes(32768);text='Narrator: AldenA paid BrinaB 95 dollars in Veldora.';fs,_=extract(text);rs=[dict(f,slot=0) for f in fs if f['kind']=='unit'];hyp='Narrator: AldenA paid BrinaB $95 in Veldora.'
        hs,a,_=repair(root,serialize(root,rs,True),[hyp]);self.assertEqual(hs,[hyp]);self.assertEqual(a[0]['bindings'][0]['state'],'UNCHANGED')
    def test_explicit_positive_and_negative_polarity(self):
        root=bytes(32768)
        for source,hyp,expected in [('Narrator: AldenA did not visit Veldora.','Narrator: AldenA visited Veldora.','did not visit'),('Narrator: AldenA paid BrinaB 95 dollars in Veldora.','Narrator: AldenA did not pay BrinaB 95 dollars in Veldora.',' paid ')]:
            fs,_=extract(source);rs=[dict(f,slot=0) for f in fs if f['kind']=='polarity'];self.assertEqual(len(rs),1);hs,a,_=repair(root,serialize(root,rs,True),[hyp]);self.assertIn(expected,hs[0]);self.assertNotIn('did not pay',hs[0])
    def test_same_predicted_name_can_bind_two_distinct_roles(self):
        root=bytes(32768);source='Narrator: AldenA paid BrinaB 95 dollars in Veldora.';hyp='Narrator: CevinC paid CevinC 95 dollars in Veldora.';fs,_=extract(source);rs=[dict(f,slot=0) for f in fs if f['kind']=='name'];hs,a,_=repair(root,serialize(root,rs,True),[hyp]);self.assertEqual(hs,[source])
if __name__=='__main__':unittest.main()
