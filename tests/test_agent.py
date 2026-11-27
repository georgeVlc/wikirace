"""Offline checks for the constrained policy; no model or GPU needed."""
import json
from collections import Counter
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from solvers.llm import (Agent, BackendError, Ollama, MODEL, DIGEST_PREFIX, DIGEST,
                                  BACK, action_schema, labels_for, legal_actions, mask_actions, AGENT_VERSION)
from wikirace.protocol import Observation
from wikirace.runner import play


def reply(choice):
    """Construct the structured chat response returned by Ollama."""
    return {'message': {'content': json.dumps({'action': choice})}, 'eval_count': 10}


def plan_reply():
    """Return the proven A345 target-profile schema."""
    return {'message': {'content': json.dumps(dict(meaning='Target meaning', bridges='Broad topic, Target concept', objective='Reach target domain'))}, 'eval_count': 10}


class Fake:
    def __init__(self, replies, grounding=None):
        """Queue responses and capture prompts and schema for inspection."""
        self.replies, self.messages, self.schemas = iter(replies), [], []
        self.grounding = plan_reply() if grounding is None else grounding
        self.ground_messages = []

    def chat(self, messages, schema, timeout):
        """Return a canned model response or raise a canned infrastructure error."""
        if "meaning" in schema["properties"]:
            self.ground_messages.append(messages)
            if isinstance(self.grounding, Exception): raise self.grounding
            return self.grounding
        self.messages.append(messages)
        self.schemas.append(schema)
        r = next(self.replies)
        if isinstance(r, Exception):
            raise r
        return r


class AgentTests(unittest.TestCase):
    def test_visible_only(self):
        """No hidden links enter the enum; exact target shortcut uses raw IDs."""
        g = {'A': ('B%20name','D'), 'B%20name': ('T', 'SECRET'), 'D': (), 'T': (), 'SECRET': ()}
        b = Fake([reply('B name')])
        r = play(g, 'A', 'T', lambda: Agent(b))
        self.assertEqual(r['route'], ['A','B%20name','T'])
        self.assertNotIn('SECRET', b.messages[0][-1]['content'])
        self.assertEqual(b.schemas[0]['properties']['action']['enum'], ['B name','D'])
        self.assertEqual(r['agent_work']['generated_tokens'],20)
        self.assertEqual(r['agent_work']['target_shortcuts'],1)

    def test_retry(self):
        """Invalid choices are diagnosed without spending a click, then retried."""
        b=Fake([reply('not visible'),reply('B')])
        r=play({'A':('B','D'),'B':('T',),'D':(),'T':()},'A','T',lambda:Agent(b))
        self.assertTrue(r['success']); self.assertEqual(r['clicks'],2)
        work=r['agent_work']; self.assertEqual(work['invalid_responses'],1)
        self.assertIn('not visible',work['rejections'][0]['message'])
        self.assertIn('rejected',b.messages[-1][-1]['content'])
        self.assertEqual(b.schemas[0], b.schemas[1])

    def test_reject_illegal(self):
        """Reject nonexistent, unavailable, extra, duplicate and malformed actions."""
        obs=Observation('A','T',('T',),('A',),0,30)
        actions=legal_actions(obs,labels_for(obs,{}))
        for response in [reply(BACK),reply('search'),reply(True),reply(['T']),{},
            {'message':{'content':'{"action":"T","action":"T"}'}},
            {'message':{'content':'{"action":"T","reason":"x"}'}},
            {'message':{'content':'{"action":'}},
            {'message':{'content':'{"action":"T"}','tool_calls':[{}]}}]:
            with self.subTest(response=response), self.assertRaises(ValueError): Agent.parse(response,actions)
        self.assertEqual(Agent.parse(reply('T'),actions).destination,'T')

    def test_title_collisions(self):
        """Distinct raw IDs and literal back-like titles remain individually selectable."""
        obs=Observation('A','B_name',('B_name','B%20name',BACK,'B name [ID: B_name]'),('S','A'),1,30)
        labels=labels_for(obs,{'S':1,'A':1}); actions=legal_actions(obs,labels)
        self.assertEqual(len(actions),5)
        self.assertEqual(set(a.destination for a in actions.values() if a.kind=='click'),set(obs.links))
        self.assertEqual(actions[BACK].kind,'back')
        self.assertEqual(len(set(labels.values())),len(labels))
        self.assertEqual(action_schema(actions)['properties']['action']['enum'],list(actions))
        self.assertFalse(action_schema(actions)['additionalProperties'])

    def test_back_and_visits(self):
        """Forced Back costs a click; local counts and stack remain correct."""
        b=Fake([reply('B'),reply('C')])
        r=play({'A':('B','C'),'B':(),'C':('T',),'T':()},'A','T',lambda:Agent(b))
        self.assertEqual(r['route'],['A','B','A','C','T'])
        state=json.loads(b.messages[-1][-1]['content'])
        self.assertEqual(state['masked_count'],0)
        self.assertEqual(state['links'],[['B',1],'C'])
        self.assertEqual(state['stack'],['A']); self.assertIsNone(state['back_to'])
        self.assertEqual(r['agent_work']['single_action_shortcuts'],1)
        self.assertEqual(r['agent_work']['model_actions'],2)

    def test_no_actions(self):
        """An empty root is stopped without an impossible schema or model request."""
        b=Fake([]); r=play({'A':(),'T':()},'A','T',lambda:Agent(b))
        self.assertEqual(r['failure'],'no_legal_actions'); self.assertEqual(r['agent_work']['requests'],0)

    def test_invalid_stop_timeout_and_infrastructure(self):
        """Failures are explicit and infrastructure errors are not counted as games."""
        g={'A':('B','C'),'B':(),'C':(),'T':()}
        for replies, reason in [([{},{}],'invalid_tool_calls'),([TimeoutError()],'model_request_timeout')]:
            r=play(g,'A','T',lambda:Agent(Fake(replies)))
            self.assertEqual(r['failure'],reason); self.assertEqual(r['clicks'],0)
        with self.assertRaises(BackendError): play(g,'A','T',lambda:Agent(Fake([BackendError()])))

    def test_preflight(self):
        """Verify actual schema payloads and GPU offload using a mock HTTP backend."""
        def request(path,payload=None,timeout=120):
            if path=='/api/chat':
                self.assertNotIn('tools',payload)
                props=payload['format']['properties']
                if 'meaning' in props: return plan_reply()
                enum=props['action']['enum']
                self.assertIn(enum,[['Computer','Music'],[BACK]])
                return reply(enum[-1])
            return {'/api/tags':{'models':[{'name':MODEL,'digest':DIGEST}]},
                    '/api/ps':{'models':[{'name':MODEL,'size':100,'size_vram':vram}]},
                    '/api/version':{'version':'test'}}[path]
        backend=Ollama()
        with patch.object(backend,'request',side_effect=request):
            vram=0
            with self.assertRaises(BackendError): backend.preflight()
            vram=100; config=backend.preflight()
            self.assertEqual(config['model_vram_bytes'],100)
            self.assertEqual(config['agent_version'],AGENT_VERSION)

    def test_cache_telemetry(self):
        """Optional server cache counters distinguish missing data from reported zero."""
        b=Fake([dict(reply('B'),prompt_eval_cached_count=15)])
        r=play({'A':('B','C'),'B':('T',),'C':(),'T':()},'A','T',lambda:Agent(b))
        self.assertEqual(r['agent_work']['cached_prompt_tokens'],15)
        self.assertEqual(r['agent_work']['cache_reporting_requests'],1)




    def test_mask_back_alias_and_goal(self):
        """Repeated destinations cannot bypass masking via Back; goal stays legal."""
        obs=Observation('B','T',('A','C','T'),('A','B'),4,30)
        actions=legal_actions(obs,labels_for(obs,{}))
        counts=Counter({('B','A'):2,('B','T'):4})
        self.assertEqual(mask_actions(obs,actions,counts,1),actions)
        self.assertEqual(set(mask_actions(obs,actions,counts,2)),{'C','T'})

    def test_mask_recycles_and_never_empty(self):
        """When all transitions have repeated, restore least-used ones."""
        obs=Observation('B','T',('C','D'),('A','B'),4,30)
        actions=legal_actions(obs,labels_for(obs,{}))
        counts=Counter({('B','A'):2,('B','C'):3,('B','D'):4})
        self.assertEqual(set(mask_actions(obs,actions,counts,2)),{BACK})
        self.assertEqual(mask_actions(obs,actions,Counter({('B','A'):2,('B','C'):2,('B','D'):2}),2),actions)

    def test_preserve_useful_revisit(self):
        """A once-used transition and an unused visited destination remain available."""
        obs=Observation('B','T',('A','C','D'),('A','B'),4,30)
        actions=legal_actions(obs,labels_for(obs,{}))
        counts=Counter({('B','A'):1,('B','C'):2})
        self.assertEqual(set(mask_actions(obs,actions,counts,2)),{'A','D',BACK})

    def test_loop_break_no_masked_shortcut(self):
        """Break a repeated cycle, but ask the model even if masking leaves one choice."""
        g={'A':('B',),'B':('A','C'),'C':('T',),'T':()}
        b=Fake([reply(BACK),reply(BACK),reply('C')])
        r=play(g,'A','T',lambda:Agent(b)); w=r['agent_work']
        # The third arrival at B has traversed B->A twice; C remains.
        self.assertEqual(r['route'],['A','B','A','B','A','B','C','T'])
        # On the repeated root visits there is only one link but a browser Back,
        # so use browser Back in the first two B decisions to preserve root stack.
        self.assertEqual(b.schemas[-1]['properties']['action']['enum'],['C'])
        self.assertEqual(w['mask_interventions'],1)
        self.assertEqual(w['model_actions'],3)
        self.assertEqual(w['single_action_shortcuts'],3)
        self.assertEqual(w['target_shortcuts'],1)
        self.assertEqual(w['requests'],4)

    def test_all_shortcuts_skip_grounding(self):
        """A forced chain and visible goal do not call the model at all."""
        b=Fake([])
        r=play({'A':('B',),'B':('T','C'),'C':(),'T':()},'A','T',lambda:Agent(b)); w=r['agent_work']
        self.assertTrue(r['success']); self.assertEqual(w['requests'],0)
        self.assertEqual(w['target_shortcuts'],1); self.assertEqual(w['single_action_shortcuts'],1)
        self.assertEqual(w['grounding_requests'],0)

    def test_profile_persists_and_no_replan(self):
        """Ground once on the first real choice and never generate another plan."""
        b=Fake([reply(str(i)) for i in range(1,12)])
        g={str(i):(str(i+1),'D') for i in range(12)}; g.update({'12':(),'D':()})
        r=play(g,'0','12',lambda:Agent(b)); w=r['agent_work']
        self.assertTrue(r['success']); self.assertEqual(w['requests'],12)
        self.assertEqual(w['grounding_success'],1); self.assertEqual(w['replan_requests'],0)
        self.assertEqual(len(b.ground_messages),1)
        self.assertEqual(json.loads(b.ground_messages[0][-1]['content']),{'target':'12'})
        self.assertEqual(json.loads(b.messages[-1][-1]['content'])['goal_profile'],{'meaning':'Target meaning','bridges':'Broad topic, Target concept'})
        self.assertTrue(all(set(x['properties'])=={'action'} for x in b.schemas))
        self.assertEqual(w['model_actions']+w['target_shortcuts']+w['single_action_shortcuts'],r['clicks'])

    def test_bad_grounding_fallback(self):
        """A bad target profile is recorded once and never terminates gameplay."""
        b=Fake([reply('B')],grounding={})
        r=play({'A':('B','C'),'B':('T',),'C':(),'T':()},'A','T',lambda:Agent(b)); w=r['agent_work']
        self.assertTrue(r['success']); self.assertEqual(w['planning_failures'],1)
        self.assertEqual(w['grounding_success'],0); self.assertEqual(w['requests'],2)
        self.assertEqual(json.loads(b.messages[0][-1]['content'])['goal_profile'],{})

    def test_exact_id_shortcut(self):
        """A decoded title collision cannot accidentally trigger the goal shortcut."""
        b=Fake([reply('B name [ID: B%20name]')]); a=Agent(b)
        obs=Observation('A','B_name',('B%20name','C'),('A',),0,30)
        self.assertEqual(a.decide(obs).destination,'B%20name')
        self.assertEqual(a.stats['target_shortcuts'],0)

    def test_grounding_validation(self):
        """The A345 validator clips long text rather than rejecting the entire profile."""
        from solvers.llm import planning_fields, GROUND_FIELDS
        v=dict(meaning='x'*120,bridges='Topic',objective='Move')
        self.assertEqual(len(planning_fields(v,GROUND_FIELDS)['meaning']),100)
        with self.assertRaises(ValueError): planning_fields(dict(v,meaning=''),GROUND_FIELDS)

