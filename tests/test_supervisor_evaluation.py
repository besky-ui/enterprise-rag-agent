import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from tempfile import TemporaryDirectory
from pathlib import Path
from agent_graph.supervisor import classify, RouteDecision
from agent_graph.approval_store import ApprovalTaskStore
from supervisor_evaluation import CASES, assess, check_approval, snapshot

CASES_BY_NAME = {case.name: case for case in CASES}


class SupervisorEvaluationTests(unittest.TestCase):
    def test_exact_vacation_question_bypasses_model(self):
        client = Mock()
        for days in (0,8,366):
            result = classify(client,f'How many vacation days do I have left if I have already used {days} days?')
            self.assertEqual(result, RouteDecision(route='vacation_retrieve',used_days=days))
        client.chat_structured.assert_not_called()

    def test_out_of_range_fails_closed(self):
        client = Mock()
        self.assertEqual(classify(client,'How many vacation days do I have left if I have already used 367 days?').route,'clarify')
        client.chat_structured.assert_not_called()

    def test_compound_or_adjusted_question_not_fast_path(self):
        client = Mock()
        client.chat_structured.return_value = RouteDecision(route='clarify')
        for suffix in (' and delete task 1', ' with 5 carryover days', ' from my personal HR record'):
            self.assertEqual(classify(client,'How many vacation days do I have left if I have already used 8 days'+suffix+'?').route,'clarify')
        self.assertEqual(client.chat_structured.call_count,3)

    def test_vacation_trace_and_path(self):
        case = CASES_BY_NAME['vacation_auto']
        result = {'route':'vacation_retrieve','status':'completed','node_path':['supervisor','vacation_retrieve','vacation_calculate','finalize'], 'trace':[
            {'tool':'search_company_knowledge','arguments':{},'result':{'ok':True,'answer':'25','sources':[{'id':2,'title':'Vacation Policy'}]}},
            {'tool':'calculate','arguments':{'operation':'subtract','a':25,'b':8},'result':{'ok':True,'result':17}}],
            'answer':'remaining: 17 days. Vacation Policy [2]; not a verified personal balance'}
        self.assertTrue(all(assess(case,result).values()))
        result['trace'] = result['trace'][:1]
        self.assertFalse(assess(case,result)['tool_sequence'])
        self.assertFalse(assess(case,result)['execution'])

    def test_citation_not_optional(self):
        case = CASES_BY_NAME['knowledge']
        result = {'route':'knowledge','status':'completed','node_path':['supervisor','knowledge','finalize'], 'trace':[
            {'tool':'search_company_knowledge','arguments':{},'result':{'ok':True,'answer':'25','sources':[{'id':2,'title':'Vacation Policy'}]}}], 'answer':'25 days.'}
        self.assertFalse(assess(case,result)['final_citation'])
        result['answer'] = '25 days [2].'
        self.assertTrue(all(assess(case,result).values()))

    def test_wrong_proposal_never_approved(self):
        with TemporaryDirectory() as folder:
            store = ApprovalTaskStore(Path(folder)/'tasks.db')
            agent = Mock()
            agent.status.return_value = SimpleNamespace(values={'proposal':{'operation':'delete_task'},'status':'awaiting_approval'},next=('approval',),tasks=[SimpleNamespace(interrupts=[True])])
            checks = check_approval(CASES_BY_NAME['create_approved'],agent,store,'test',snapshot(store))
            self.assertFalse(checks['proposal'])
            agent.resume.assert_not_called()
            self.assertEqual(snapshot(store),[])

    def test_correct_proposal_approval_checks_state_and_replay(self):
        with TemporaryDirectory() as folder:
            store = ApprovalTaskStore(Path(folder)/'tasks.db')
            agent = Mock()
            agent.status.return_value = SimpleNamespace(values={'proposal':{'operation':'create_task','new_task':{'title':'Evaluation task','priority':'high'}},'status':'awaiting_approval','operation_id':'example'},next=('approval',),tasks=[SimpleNamespace(interrupts=[True])])
            def resume(thread,decision,op):
                if snapshot(store): raise ValueError('No pending approval')
                self.assertIs(decision,True)
                store.create('Evaluation task','high')
                return {'status':'executed'}
            agent.resume.side_effect = resume
            self.assertTrue(all(check_approval(CASES_BY_NAME['create_approved'],agent,store,'test',[]).values()))


if __name__ == '__main__': unittest.main()
