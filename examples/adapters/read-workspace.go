// Read a Core project with the Go standard library and an installed native CLI.
package main

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
)

const schema = "nirs4all.native-workspace.v1"

type view struct {
	Schema      string `json:"schema"`
	WorkspaceID string `json:"workspace_id"`
	ProjectID   string `json:"project_id"`
	Revision    int64  `json:"revision"`
	// Leave owner evidence intact, including integers larger than 2^53.
	Result json.RawMessage `json:"result"`
}

func inspect(project string, operation map[string]string) (view, error) {
	var response view
	input, err := os.CreateTemp("", "workspace-*.json")
	if err != nil {
		return response, err
	}
	defer os.Remove(input.Name())
	err = json.NewEncoder(input).Encode(map[string]any{
		"schema": schema, "read_only": true, "operation": operation,
	})
	closeErr := input.Close()
	if err != nil {
		return response, err
	}
	if closeErr != nil {
		return response, closeErr
	}

	cli := os.Getenv("NIRS4ALL_CORE_CLI")
	if cli == "" {
		cli = "nirs4all-core-archive"
	}
	cmd := exec.Command(cli, "workspace", "--workspace", project, "--input", input.Name())
	cmd.Stderr = os.Stderr
	data, err := cmd.Output()
	if err != nil {
		return response, err
	}
	if err := json.Unmarshal(data, &response); err != nil {
		return response, err
	}
	if response.Schema != schema {
		return response, fmt.Errorf("unsupported workspace schema %q", response.Schema)
	}
	return response, nil
}

func main() {
	if len(os.Args) < 2 || len(os.Args) > 4 || (len(os.Args) == 4 && os.Args[3] != "--plan") {
		fmt.Fprintln(os.Stderr, "Usage: read-workspace PROJECT [RUN_ID [--plan]]")
		os.Exit(2)
	}
	operation := map[string]string{"name": "list"}
	if len(os.Args) >= 3 {
		operation = map[string]string{"name": "query", "run_id": os.Args[2]}
		if len(os.Args) == 4 {
			operation["name"] = "plan_installations"
		}
	}
	response, err := inspect(os.Args[1], operation)
	if err == nil {
		err = json.NewEncoder(os.Stdout).Encode(response)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
