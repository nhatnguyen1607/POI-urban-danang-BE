const dns = require('node:dns');

// Prefer the working IPv4 path on networks that advertise unusable IPv6.
// This does not override DNS answers, proxies, TLS or browser protections.
function configureNetwork(env = process.env) {
  const order = env.URBANAGENT_DNS_RESULT_ORDER || 'ipv4first';
  if (!['ipv4first', 'verbatim'].includes(order)) throw new Error('INVALID_DNS_RESULT_ORDER');
  dns.setDefaultResultOrder(order);
  return order;
}
module.exports = { configureNetwork };
