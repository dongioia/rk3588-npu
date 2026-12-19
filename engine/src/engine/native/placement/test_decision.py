# SPDX-License-Identifier: AGPL-3.0-only
import unittest
from decision import finish, review


def sample(a,b):
    return dict(prefill=a,decode=b,total=a+b)


def fixture():
    flags = dict.fromkeys(('exact','full_graph','clocks','a76_only',
                           'held_out','memory_ok','same_state','resident'), True)
    flags.update(metric='prefill',blocks=[
        [dict(stock=sample(100,50),cpu=sample(95,50),candidate=sample(85,50))
         for _ in range(2)] for _ in range(15)])
    return flags


class Checks(unittest.TestCase):
    def test_overlap(self):
        graph=[('pack',['cpu'],[],2),('gate',['gpu'],['pack'],7),
               ('expert',['cpu'],['pack'],4),('join',['cpu'],['gate','expert'],1)]
        self.assertEqual(finish(graph)['join'],10)
        self.assertEqual(finish(graph,{'gpu':4})['join'],12)
        graph[1][1].append('cpu')
        self.assertEqual(finish(graph)['join'],14)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            finish([('gate',['gpu'],['unknown'],4)])
        with self.assertRaises(ValueError):
            finish([('gate',['gpu'],[],float('nan'))])

    def test_reject(self):
        self.assertEqual(review({})['decision'],'keep')
        f=fixture()
        f['blocks'].pop()
        self.assertEqual(review(f)['decision'],'keep')
        self.assertEqual(review(dict(fixture(),exact=False))['decision'],'keep')

    def test_controls(self):
        f=fixture()
        self.assertEqual(review(f)['decision'],'eligible')
        for b in f['blocks']:
            for r in b:
                r['cpu']=sample(88,50)
        self.assertEqual(review(f)['decision'],'keep')

    def test_tail(self):
        f=fixture()
        f['blocks'][0][0]['candidate']['total']=500
        self.assertEqual(review(f)['decision'],'keep')


if __name__=='__main__':
    unittest.main()
