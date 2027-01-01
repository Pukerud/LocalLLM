"""No SSH, GPUs, real model files, runtime launches or miner commands."""
from contextlib import ExitStack, contextmanager
import copy
import os
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from localllm.core.engine_safety import SafetyError
from localllm.hive import ajax_assets as A, ajax_profile as P, ajax_supervisor as V, switch_status as W
from localllm.hive import hostllm_menu as UI, model_library as lib
from scripts import ajax as admin, ajax_gateway as net, model_storage


class Ajax(unittest.TestCase):
    def test_pinned_inventory(self):
        self.assertEqual(sum(pin[0] for pin in A.PINS.values()), 12860025577)
        self.assertEqual(len(A.PINS), 19)
        for key in A.PINS:
            url = A.url(key)
            self.assertIn(A.JEFF if key.startswith('base/') else A.GGUF, url)
            self.assertNotIn('Q4', url)
        self.assertIn('3cf045d8', A.url('base/model.safetensors'))
        self.assertEqual(sum(key.endswith('/readout.safetensors') for key in A.PINS), 3)

    def test_missing_damaged_or_unapproved_is_not_switchable(self):
        model = next(m for m in lib.catalog() if m.number == 29)
        ready = lib.Inventory(model, (), (), (), ())
        with patch.object(UI, 'ajax_authorized', return_value=None):
            self.assertEqual(model_storage.route(ready, admin.QWEN, None), 'inspect')
        with patch.object(UI, 'ajax_authorized', return_value=P.CASE):
            self.assertEqual(model_storage.route(ready, admin.QWEN, None), 'switch')
            for missing, invalid, setup in [((1,), (), ()), ((), ('wrong',), ()), ((), (), ('runtime',))]:
                self.assertEqual(model_storage.route(lib.Inventory(model, (), missing, invalid, setup), admin.QWEN, None), 'inspect')

    def test_role_geometry_and_environment(self):
        args = P.model_args()
        for key, value in (('--host', '127.0.0.1'), ('--port', '18080'), ('--parallel', '1'), ('--ctx-size', '262144'),
                           ('--cache-type-k', 'f16'), ('--temp', '1.0'), ('--top-p', '0.95')):
            self.assertEqual(args[args.index(key) + 1], value)
        self.assertEqual(Path(args[args.index('--lora') + 1]).name, 'ajax-adapter-f32.gguf')
        self.assertIn('--mmproj', args)
        with patch.object(Path, 'resolve', lambda self, **kw: self):
            for role in P.ROLES:
                service = P.Service(role, Path('/run/synthetic'))
                env = service.environment(token='test')
                self.assertEqual(env['CUDA_VISIBLE_DEVICES'], P.GPUS[0] if role == 'model' else '')
                self.assertNotIn('STRATA_API_KEY', env)
                self.assertFalse(any('PASSWORD' in k for k in env))
                with self.assertRaises(SafetyError):
                    service.argv('other', service.LAN)
            with self.assertRaises(SafetyError):
                P.Service('extra', Path('/run/synthetic'))

    def test_sandbox(self):
        argv = P.agent_args(Path('/run/synthetic'))
        self.assertIn('--unshare-all', argv)
        self.assertIn('--die-with-parent', argv)
        self.assertNotIn('--share-net', argv)
        self.assertEqual(argv[argv.index('--cap-drop') + 1], 'ALL')
        for path in ('/home/user', '/dev/nvidia', '/hive', '/var/run/docker.sock', '/etc/shadow', '/root'):
            self.assertNotIn(path, ' '.join(argv))
        self.assertEqual(argv.count('--bind'), 2)

    def test_lan_host_and_origin(self):
        host = ['192.168.1.69:7011']
        origin = ['http://' + host[0]]
        self.assertTrue(net.permitted('192.168.1.5', 7011, host, origin))
        self.assertTrue(net.permitted('192.168.1.5', 7011, host, []))
        for peer, names, origins in [('192.168.2.1', host, []), ('192.168.1.5', host * 2, origin),
                                     ('192.168.1.5', host, origin * 2), ('192.168.1.5', host, ['null']),
                                     ('192.168.1.5', ['example.org'], []), ('192.168.1.5', host, ['http://other'])]:
            self.assertFalse(net.permitted(peer, 7011, names, origins))
        for addr in ('192.168.1.1', '10.0.0.1', '127.0.0.1', '169.254.169.254', '100.64.0.2', '0.0.0.0', '224.0.0.1'):
            self.assertFalse(net.external(addr))
        self.assertNotIn('/lora-adapters', net.INFERENCE)
        self.assertNotIn('/props', net.INFERENCE)
        self.assertFalse(net.local_media([{'content': [{'image_url': {'url': 'http://localhost'}}]}]))
        self.assertTrue(net.local_media([{'content': [{'image_url': {'url': 'data:image/png;base64,AAAA'}}]}]))

    def test_auth_and_both_routers_mandatory(self):
        want = W.target(A.PROFILE)
        responses = {(A.LAN, '/health'): {'status': 'ok'}, (A.LAN, '/v1/models'): {'data': [{'id': A.PROFILE,
                     'meta': {'n_ctx_train': A.CTX}}]}, (A.LAN, '/props'): {'total_slots': 1,
                     'default_generation_settings': {'n_ctx': A.CTX}, 'modalities': {'vision': True}},
                     (A.ROUTER, '/health'): {'status': 'ready', 'adapters': dict.fromkeys(net.ROUTERS)},
                     (A.UI, '/api/auth/status'): {'configured': True, 'authenticated': False, 'signup_enabled': False}}
        with patch.object(W, 'get', side_effect=lambda endpoint, path: data[endpoint, path]):
            data = copy.deepcopy(responses)
            self.assertTrue(W.ready(want))
            for addr, path, field, value in ((A.UI, '/api/auth/status', 'configured', False),
                                             (A.UI, '/api/auth/status', 'authenticated', True),
                                             (A.ROUTER, '/health', 'adapters', {'ajax-router': 1}),
                                             (A.LAN, '/props', 'total_slots', 2),
                                             (A.LAN, '/props', 'default_generation_settings', {'n_ctx': 65536})):
                data = copy.deepcopy(responses)
                data[addr, path][field] = value
                with self.assertRaises(SafetyError):
                    W.ready(want)
            data[A.LAN, '/health'] = None
            self.assertFalse(W.ready(want))

    def test_busy_even_between_requests(self):
        sample = {'time': 400, 'live': {'state': 'idle', 'parallel': 4,
                  'slots': [{'state': 'idle', 'slot': i} for i in range(4)],
                  'running': 0, 'queued': 0, 'waiting': 0, 'admitting': 0, 'outside_slots': 0},
                  'requests': [{'time': 100}], 'totals': {'requests': 1}}
        self.assertEqual(admin.qwen_idle(400, sample), 1)
        for key in ('queued', 'running', 'admitting', 'waiting', 'outside_slots'):
            with self.assertRaises(SafetyError):
                admin.qwen_idle(400, {**sample, 'live': {**sample['live'], key: 1}})
        for requests in ([], [{'time': 393}]):
            with self.assertRaises(SafetyError):
                admin.qwen_idle(400, {**sample, 'requests': requests})

    def test_no_different_route_or_missing_grant(self):
        for source, target in ((admin.QWEN, admin.QWEN), (A.PROFILE, 'other'), (UI.HY41, A.PROFILE)):
            with self.assertRaises(SafetyError):
                admin.route('switch', source, target)
        with patch.object(admin.L, 'present', return_value=False), patch.object(admin, 'live', return_value=()), \
                patch.object(P, 'preflight', side_effect=SafetyError('missing')), patch.object(admin.stock, 'stock') as cli:
            with self.assertRaisesRegex(SafetyError, 'missing'):
                admin.transaction(None, 'switch', admin.QWEN, A.PROFILE)
            cli.assert_not_called()

    def test_no_ownership_change_or_extra_gpu(self):
        row = f'{P.GPUS[0]}, 123, 15000'
        with patch.object(V.E, 'command_output', return_value=row) as read:
            V.gpu({'pid': 123}, True)
            for wrong in ('', row.replace('123,', '321,'), row + '\n' + row, row.replace(P.GPUS[0], P.GPUS[1])):
                read.return_value = wrong
                with self.assertRaises(SafetyError):
                    V.gpu({'pid': 123}, True)
        with patch.object(admin, 'live', return_value=('new',)), patch.object(admin.stock, 'stock') as cli:
            with self.assertRaises(SafetyError):
                admin.quiet_stop(None, admin.QWEN, ('original', (), {}), ())
            cli.assert_not_called()

    def test_runtime_seal_covers_links_mode_and_bytes(self):
        with TemporaryDirectory() as folder:
            rt = Path(folder)
            binary = rt / 'stub'
            binary.write_bytes(b'a')
            alias = rt / 'alias'
            alias.symlink_to('stub')
            def seal():
                return P.tree(rt, owner=os.getuid())
            first = seal()
            binary.write_bytes(b'b')
            self.assertNotEqual(first, seal())
            binary.chmod(0o666)
            with self.assertRaises(SafetyError):
                seal()
            binary.chmod(0o600)
            alias.unlink()
            alias.symlink_to('..')
            with self.assertRaises(SafetyError):
                seal()

    def test_activation_requires_exact_runtime_and_policy(self):
        grant = {'phase': 'normal-hive', 'case': P.CASE, 'policy': {'engine': 'approved'}}
        with patch.object(P, 'contract', return_value=grant), patch.object(P.F, 'checked_json') as read:
            read.return_value = grant
            self.assertEqual(P.authorize_activation(), grant)
            for diff in ({'phase': 'trial'}, {'case': 'different'}, {'policy': {'engine': 'unknown'}}):
                read.return_value = {**grant, **diff}
                with self.assertRaises(SafetyError):
                    P.authorize_activation()

    def test_partial_start_unwinds_direct_children_in_reverse(self):
        events = []
        class Child:
            def __init__(self, service, *unused):
                self.role = service.role

            def start(self, log):
                events.append('start ' + self.role)
                if self.role == 'agent':
                    raise SafetyError('agent failed')

            def stop(self):
                events.append('stop ' + self.role)

        with TemporaryDirectory() as d, patch.object(V.L, 'Owned', Child), patch.object(V, 'wait_for', return_value=True), \
                patch.object(Path, 'resolve', lambda self, **kw: self), self.assertRaisesRegex(SafetyError, 'agent failed'):
            with ExitStack() as stack:
                jobs = {}
                for role in P.ROLES:
                    V.start_role(role, Path(d), jobs, lambda: None, stack)
        self.assertEqual(events, ['start model', 'start router', 'start agent', 'stop agent', 'stop router', 'stop model'])

    def test_rental_or_new_socket_blocks_stock_stop(self):
        mark = ((1, 2, 3), (4, 5, 6))
        before = ('snapshot', ((mark, 'socket', 'grant'), 'token', 4), {})
        with patch.object(admin, 'live', return_value=before), patch.object(admin.stock, 'stock') as cli, \
                patch.object(W, 'checkpoint', return_value=mark), patch.object(admin.L, 'present', return_value=False), \
                patch.object(admin.H, 'active_api_connections', return_value=True) as sockets, \
                patch.object(admin.E, 'docker_empty', side_effect=SafetyError('renter')):
            with self.assertRaisesRegex(SafetyError, 'Client arrived'):
                admin.quiet_stop(None, admin.QWEN, before, ())
            sockets.return_value = False
            with self.assertRaisesRegex(SafetyError, 'renter'):
                admin.quiet_stop(None, admin.QWEN, before, ())
            cli.assert_not_called()

    def test_transaction_lock_order_and_pending_on_interruption(self):
        locks = []
        @contextmanager
        def locked(m, path, mode):
            locks.append((path.name, mode))
            yield lambda: None

        with TemporaryDirectory() as d, patch.object(A, 'PENDING', Path(d) / 'pending'), \
                patch.object(admin.stock, 'locked', locked), patch.object(admin, 'live', return_value=('owner',)), \
                patch.object(admin, 'quiet_stop', side_effect=SafetyError('changed during stock stop')) as action, \
                patch.object(admin.stock, 'stock') as cli:
            m = SimpleNamespace(STATE=Path(d), package=SimpleNamespace(LOCK=Path(d) / 'selector'))
            with self.assertRaisesRegex(SafetyError, 'changed during'):
                admin.transaction(m, 'stop', A.PROFILE, None)
            self.assertTrue(A.PENDING.is_file())
            with self.assertRaisesRegex(SafetyError, 'Prior Ajax interruption'):
                admin.transaction(m, 'stop', A.PROFILE, None)
            self.assertEqual(locks, [('lifecycle.lock', 0o644), ('selector', 0o600)])
            self.assertEqual(action.call_count, 1)
            cli.assert_not_called()

    def test_selected_only_never_issues_miner_commands(self):
        @contextmanager
        def locked(*args):
            yield lambda: None

        with TemporaryDirectory() as d, patch.object(A, 'PENDING', Path(d) / 'pending'), \
                patch.object(admin.stock, 'locked', locked), patch.object(admin, 'cold', return_value='cold'), \
                patch.object(admin.S.q4h, 'preflight'), patch.object(admin.stock, 'sources'), \
                patch.object(admin, 'choose') as choose, patch.object(admin.stock, 'stock') as cli:
            m = SimpleNamespace(STATE=Path(d), package=SimpleNamespace(LOCK=Path(d) / 'selector'))
            admin.transaction(m, 'select', A.PROFILE, admin.QWEN)
            choose.assert_called_once_with(m, A.PROFILE, admin.QWEN, 'cold')
            self.assertFalse(A.PENDING.exists())
            cli.assert_not_called()

    def test_one_install_window_no_relaunch_no_grant_fallback(self):
        boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        grant = {'phase': 'normal-hive', 'case': P.CASE}
        trial = {'phase': 'initial-hive', 'start': 55, 'boot': boot, 'contract': grant}
        mark = ((1, 2, 3), (4, 5, 6))
        with TemporaryDirectory() as d, patch.object(A, 'SPENT', Path(d) / 'attempt'), \
                patch.object(A, 'COMMISSION', Path(d) / 'window'), patch.object(A, 'APPROVAL', Path(d) / 'normal'), \
                patch.object(P, 'contract', return_value=grant), patch.object(P.F, 'checked_json',
                side_effect=lambda p, **kw: V.json.loads(p.read_text())), patch.object(P.time, 'monotonic_ns') as clock:
            V.create(A.COMMISSION, trial)
            for t in (54, 1800_000_000_055):
                clock.return_value = t
                with self.assertRaises(SafetyError):
                    V.launch_permission(mark)
            self.assertFalse(A.SPENT.exists())
            clock.return_value = 56
            check = V.launch_permission(mark)
            self.assertEqual(check(), grant)
            with self.assertRaises(FileExistsError):
                V.launch_permission((mark[0], (7, 8, 9)))
            V.create(A.APPROVAL, grant)
            self.assertEqual(check(), grant)
            A.APPROVAL.unlink()
            with self.assertRaises(FileNotFoundError):
                check()

    def test_preview_missing_runtime(self):
        with patch('builtins.print') as display:
            item = lib.scan(next(m for m in lib.catalog() if m.number == 29))
            model_storage.preview(lib.Inventory(item.model, (), (), (), (P.SEAL,)))
            self.assertIn(str(P.SEAL), display.call_args.args[0])

    def test_claim_is_not_replayable(self):
        with TemporaryDirectory() as folder, patch.object(A, 'STATE', Path(folder)):
            V.boot_claim(((1, 2, 3), (4, 5, 6)))
            with self.assertRaises(FileExistsError):
                V.boot_claim(((1, 2, 3), (4, 5, 6)))
            V.boot_claim(((1, 2, 3), (4, 5, 7)))
            self.assertEqual(len(list(A.STATE.iterdir())), 2)
