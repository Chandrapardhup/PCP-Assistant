// Frontend configuration separated from source code
(function () {
  var env = window.__ENV__ || {};
  window.APP_CONFIG = {
    API_BASE_URL: (env.API_BASE_URL || "").replace(/\/+$/, ""),
    GOOGLE_CLIENT_ID: env.GOOGLE_CLIENT_ID || ""
  };
})();
