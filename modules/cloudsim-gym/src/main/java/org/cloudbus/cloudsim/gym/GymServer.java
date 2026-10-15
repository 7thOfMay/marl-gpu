package org.cloudbus.cloudsim.gym;

import py4j.GatewayServer;

/**
 * Starts a Py4J gateway whose entry point is a {@link CloudSimGymEnv}. Use it
 * to run the JVM yourself (e.g. under a debugger) and connect from Python with
 * {@code CloudSimGpuEnv(port=...)}; otherwise Python launches the JVM itself.
 *
 * <pre>java -jar cloudsim-gym-7.0.1-jar-with-dependencies.jar [port]</pre>
 */
public class GymServer {

	public static void main(String[] args) {
		int port = args.length > 0 ? Integer.parseInt(args[0]) : GatewayServer.DEFAULT_PORT;
		GatewayServer server = new GatewayServer(new CloudSimGymEnv(), port);
		server.start();
		System.out.println("CloudSim gym gateway listening on port " + server.getListeningPort());
	}
}
